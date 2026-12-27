"""Labelled photos of one object, stored in YOLO format.

data/<object>/images/<name>.jpg
data/<object>/labels/<name>.txt   one "0 x_center y_center width height" line per
                                  object, from 0 to 1; empty if there is none
"""

import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .types import Box

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_SAFE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")


def check_name(name: str) -> str:
    """Names become folder names, so only allow simple ones."""
    if not _SAFE_NAME.fullmatch(name):
        raise ValueError("Use only lowercase letters, numbers, - and _ in names")
    return name


class Dataset:
    def __init__(self, object_name: str):
        self.name = check_name(object_name)
        self.images = DATA_DIR / self.name / "images"
        self.labels = DATA_DIR / self.name / "labels"

    def add(self, frame: np.ndarray, boxes: list[Box]) -> str:
        """Save a photo. Boxes are x1, y1, x2, y2 from 0 to 1. Returns its name."""
        lines = []
        for x1, y1, x2, y2 in boxes:
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError("Box is outside the photo")
            values = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            lines.append("0 " + " ".join(f"{v:.6f}" for v in values) + "\n")
        self.images.mkdir(parents=True, exist_ok=True)
        self.labels.mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        # Two photos can be saved within one tick of the clock.
        while self.image_path(photo := f"{now:%Y%m%d-%H%M%S-%f}").exists():
            now += timedelta(microseconds=1)
        # imencode + write_bytes also works in folders with accents on Windows.
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("Could not encode the photo")
        self.image_path(photo).write_bytes(jpeg.tobytes())
        self.label_path(photo).write_text("".join(lines))
        return photo

    def image_path(self, photo: str) -> Path:
        return self.images / f"{check_name(photo)}.jpg"

    def label_path(self, photo: str) -> Path:
        return self.labels / f"{check_name(photo)}.txt"

    def photos(self) -> list[str]:
        """Names of all labelled photos, oldest first."""
        return sorted(p.stem for p in self.labels.glob("*.txt"))

    def boxes(self, photo: str) -> list[Box]:
        boxes = []
        for line in self.label_path(photo).read_text().splitlines():
            x, y, w, h = (float(v) for v in line.split()[1:])
            boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        return boxes

    def read(self, photo: str) -> np.ndarray:
        data = np.frombuffer(self.image_path(photo).read_bytes(), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Photo {photo} is damaged")
        return image

    def delete(self, photo: str) -> None:
        self.label_path(photo).unlink(missing_ok=True)
        self.image_path(photo).unlink(missing_ok=True)

    def cover(self) -> dict | None:
        """A photo that shows the object, and where it is in it."""
        for path in sorted(self.labels.glob("*.txt")):
            if path.stat().st_size:
                return {"photo": path.stem, "box": self.boxes(path.stem)[0]}
        return None

    def counts(self) -> tuple[int, int]:
        """Photos with the object, and photos without it."""
        sizes = [p.stat().st_size for p in self.labels.glob("*.txt")]
        with_object = sum(size > 0 for size in sizes)
        return with_object, len(sizes) - with_object


def remove_object(name: str, model_dir: Path) -> None:
    """Take an object out of the app. Its files are moved aside, not deleted.

    They go to "_removed" folders, a name that objects cannot have.
    """
    check_name(name)
    aside = f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
    paths = [DATA_DIR / name, model_dir / f"{name}.onnx", model_dir / f"{name}.json"]
    for path in paths:
        if path.exists():
            target = path.parent / "_removed" / (aside + path.suffix)
            target.parent.mkdir(exist_ok=True)
            path.rename(target)


def list_objects() -> list[str]:
    return sorted(p.parent.name for p in DATA_DIR.glob("*/labels"))
