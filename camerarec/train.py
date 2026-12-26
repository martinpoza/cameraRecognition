"""Train a detector for a new object from the photos in data/<object>.

Run with: python -m camerarec.train pen

It starts from a model that already knows 80 objects (SSDLite MobileNetV3) and
fine-tunes it. Progress is printed as one JSON object per line, which is how the
web page follows it. The result goes to models/custom/<object>.onnx.
"""

import argparse
import ctypes
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.image_list import ImageList

from .dataset import Dataset
from .detectors import BUILT_IN
from .detectors.custom import INPUT_SIZE, CustomDetector, to_blob
from .models import CUSTOM_DIR, SSDLITE, require
from .tracker import iou

MIN_PHOTOS = 20  # photos with the object
BATCH_SIZE = 8
CACHE_SIDE = 480  # photos are shrunk to this before augmentation


def report(**values) -> None:
    print(json.dumps(values), flush=True)


def keep_awake() -> None:
    """Stop Windows from sleeping when idle, until this process ends."""
    if sys.platform == "win32":
        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)


def split(photos: list[str]) -> tuple[list[str], list[str]]:
    """Hold out about 20% for testing.

    Photos taken one after another look alike, so whole runs of consecutive photos
    are held out. Picking them at random would make results look too good.
    """
    train, test = [], []
    for i, photo in enumerate(photos):
        tenth = i * 10 // len(photos)
        (test if tenth in (3, 8) else train).append(photo)
    return train, test


def load(dataset: Dataset, photos: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    samples = []
    for photo in photos:
        image = dataset.read(photo)
        scale = min(1.0, CACHE_SIDE / max(image.shape[:2]))
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        boxes = np.array(dataset.boxes(photo), np.float32).reshape(-1, 4)
        samples.append((image, boxes))
    return samples


def augment(
    image: np.ndarray, boxes: np.ndarray, rng: random.Random
) -> tuple[np.ndarray, np.ndarray]:
    """Random flip, zoom, shift and light, so the model does not memorise photos."""
    height, width = image.shape[:2]
    scale = rng.uniform(0.6, 1.5)
    free_x, free_y = width * (1 - scale), height * (1 - scale)
    shift_x, shift_y = rng.uniform(0, 1) * free_x, rng.uniform(0, 1) * free_y
    flip = rng.random() < 0.5
    matrix = np.array([[scale, 0, shift_x], [0, scale, shift_y]], np.float32)
    if flip:
        matrix[0] = (-scale, 0, width - shift_x)
    image = cv2.warpAffine(image, matrix, (width, height), borderValue=(114, 114, 114))
    gain, offset = rng.uniform(0.6, 1.4), rng.uniform(-25, 25)
    tint = np.array([rng.uniform(0.9, 1.1) for _ in range(3)])
    image = np.clip(image * (gain * tint) + offset, 0, 255).astype(np.uint8)

    moved = boxes * scale + np.array([shift_x / width, shift_y / height] * 2)
    if flip:
        moved[:, [0, 2]] = 1 - moved[:, [2, 0]]
    clipped = moved.clip(0, 1)
    area = (moved[:, 2:] - moved[:, :2]).prod(axis=1)
    visible = (clipped[:, 2:] - clipped[:, :2]).clip(0).prod(axis=1)
    return image, clipped[visible > 0.4 * area].astype(np.float32)


def build_model() -> nn.Module:
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(require(SSDLITE), weights_only=True))
    # Replace the 91-class output with two classes: background and our object.
    head = model.head.classification_head
    for block in head.module_list:
        old = block[1]
        anchors = old.out_channels // head.num_columns
        block[1] = nn.Conv2d(old.in_channels, anchors * 2, 1)
        nn.init.normal_(block[1].weight, std=0.01)
        nn.init.zeros_(block[1].bias)
    head.num_columns = 2
    # to_blob already resizes and normalises.
    model.transform.image_mean = [0.0, 0.0, 0.0]
    model.transform.image_std = [1.0, 1.0, 1.0]
    return model


class ExportModel(nn.Module):
    """Input image to boxes (0 to 1) and scores, ready for CustomDetector."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.backbone, self.head = model.backbone, model.head
        image = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
        features = list(self.backbone(image).values())
        images = ImageList(image, [(INPUT_SIZE, INPUT_SIZE)])
        anchors = model.anchor_generator(images, features)[0]
        self.register_buffer("size", anchors[:, 2:] - anchors[:, :2])
        self.register_buffer("center", (anchors[:, 2:] + anchors[:, :2]) / 2)

    def forward(self, image):
        output = self.head(list(self.backbone(image).values()))
        offsets = output["bbox_regression"][0]
        # The model's box coding scales offsets by 10 and sizes by 5.
        center = offsets[:, :2] / 10 * self.size + self.center
        size = torch.exp((offsets[:, 2:] / 5).clamp(max=4.0)) * self.size
        boxes = torch.cat((center - size / 2, center + size / 2), dim=1) / INPUT_SIZE
        return boxes, output["cls_logits"][0].softmax(dim=1)[:, 1]


def export(model: nn.Module, path: Path) -> None:
    model.eval()
    image = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    with torch.no_grad():
        torch.onnx.export(
            ExportModel(model).eval(), (image,), str(path), dynamo=True,
            external_data=False, verbose=False,
            input_names=["image"], output_names=["boxes", "scores"],
        )


def evaluate(detect, samples) -> dict[str, int]:
    """Count objects found, objects missed and false alarms on unseen photos."""
    found = total = false_alarms = 0
    for image, boxes in samples:
        height, width = image.shape[:2]
        expected = [tuple(box * (width, height, width, height)) for box in boxes]
        total += len(expected)
        for detection in sorted(detect(image), key=lambda d: -d.confidence):
            best = max(expected, key=lambda box: iou(box, detection.box), default=None)
            if best is not None and iou(best, detection.box) >= 0.5:
                expected.remove(best)
                found += 1
            else:
                false_alarms += 1
    return {"found": found, "total": total, "false_alarms": false_alarms}


def train(name: str, epochs: int) -> None:
    torch.manual_seed(0)
    rng = random.Random(0)
    dataset = Dataset(name)
    if name in BUILT_IN:
        raise ValueError(f"'{name}' is the name of a built-in detector")
    photos = dataset.photos()
    positive = [p for p in photos if dataset.boxes(p)]
    negative = [p for p in photos if p not in set(positive)]
    if len(positive) < MIN_PHOTOS:
        raise ValueError(
            f"Need at least {MIN_PHOTOS} photos with the object, found {len(positive)}"
        )
    report(state="loading", epochs=epochs)
    (train_pos, test_pos), (train_neg, test_neg) = split(positive), split(negative)
    samples = load(dataset, train_pos + train_neg)
    test_samples = load(dataset, test_pos + test_neg)

    model = build_model()
    head = list(model.head.parameters())
    learning_rates = [2e-4, 1e-3]
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": learning_rates[0]},
            {"params": head, "lr": learning_rates[1]},
        ],
        weight_decay=1e-4,
    )
    batches = -(-len(samples) // BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, learning_rates, total_steps=epochs * batches, pct_start=0.15
    )

    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()  # batches are too small to update these statistics

    started = time.perf_counter()
    steps, step, reported = epochs * batches, 0, -1
    for epoch in range(1, epochs + 1):
        rng.shuffle(samples)
        losses = []
        for start in range(0, len(samples), BATCH_SIZE):
            images, targets = [], []
            for image, boxes in samples[start : start + BATCH_SIZE]:
                image, boxes = augment(image, boxes, rng)
                images.append(torch.from_numpy(to_blob(image)))
                targets.append(
                    {
                        "boxes": torch.from_numpy(boxes * INPUT_SIZE),
                        "labels": torch.ones(len(boxes), dtype=torch.int64),
                    }
                )
            loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
            step += 1
            # 100% is kept for when the model is tested and ready to use.
            percent = min(99, step * 100 // steps)
            if percent > reported:
                reported = percent
                elapsed = time.perf_counter() - started
                report(
                    state="training", percent=percent, epoch=epoch, epochs=epochs,
                    loss=round(float(np.mean(losses)), 3),
                    seconds_left=round(elapsed / step * (steps - step)),
                )

    # Test the exported file itself, exactly as the app will run it.
    report(state="testing", percent=99, epoch=epochs, epochs=epochs)
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CUSTOM_DIR) as folder:
        path = Path(folder) / f"{name}.onnx"
        export(model, path)
        results = evaluate(CustomDetector(path).detect, test_samples)
        os.replace(path, CUSTOM_DIR / path.name)
    results |= {"photos": len(photos), "trained_at": time.strftime("%Y-%m-%d %H:%M")}
    (CUSTOM_DIR / f"{name}.json").write_text(json.dumps(results))
    report(state="done", percent=100, epoch=epochs, epochs=epochs, results=results)


def main() -> None:
    parser = argparse.ArgumentParser(prog="camerarec.train", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="object to train, e.g. pen")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    keep_awake()
    try:
        train(args.name, args.epochs)
    except (ValueError, FileNotFoundError) as error:
        report(state="failed", error=str(error))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
