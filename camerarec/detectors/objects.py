"""Detection of 80 everyday object types with YOLOX-Tiny (COCO classes)."""

import cv2
import numpy as np

from ..models import YOLOX_TINY, require
from ..runtime import load_session
from ..types import Detection

COCO_LABELS = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,"
    "fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,"
    "elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,"
    "skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,"
    "surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,"
    "apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,"
    "potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,"
    "cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,"
    "teddy bear,hair drier,toothbrush"
).split(",")

STRIDES = (8, 16, 32)


class ObjectDetector:
    def __init__(self, min_confidence: float = 0.45, nms_threshold: float = 0.45):
        self.min_confidence = min_confidence
        self.nms_threshold = nms_threshold
        self.session = load_session(require(YOLOX_TINY))
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = model_input.shape[2]
        self.grid, self.strides = self._build_grid()
        self._last: tuple[np.ndarray, list[Detection]] | None = None

    def _build_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """The model predicts offsets from grid cells; this lists those cells."""
        grids, strides = [], []
        for stride in STRIDES:
            cells = self.size // stride
            ys, xs = np.mgrid[:cells, :cells]
            grids.append(np.stack((xs, ys), axis=-1).reshape(-1, 2))
            strides.append(np.full((cells * cells, 1), stride))
        return np.concatenate(grids), np.concatenate(strides)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Asking again about the same frame costs nothing."""
        if self._last is None or self._last[0] is not frame:
            self._last = (frame, self._detect(frame))
        return list(self._last[1])

    def _detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        scale = min(self.size / height, self.size / width)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        padded = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)

        output = self.session.run(None, {self.input_name: blob})[0][0]
        class_scores = output[:, 4:5] * output[:, 5:]
        class_ids = class_scores.argmax(axis=1)
        scores = class_scores.max(axis=1)
        keep = scores >= self.min_confidence
        if not keep.any():
            return []

        centers = (output[keep, :2] + self.grid[keep]) * self.strides[keep] / scale
        sizes = np.exp(output[keep, 2:4]) * self.strides[keep] / scale
        top_left = centers - sizes / 2
        scores, class_ids = scores[keep], class_ids[keep]

        chosen = cv2.dnn.NMSBoxesBatched(
            np.hstack((top_left, sizes)).tolist(),
            scores.tolist(),
            class_ids.tolist(),
            self.min_confidence,
            self.nms_threshold,
        )
        corners = np.hstack((top_left, top_left + sizes))
        corners = corners.clip(0, (width, height, width, height))
        return [
            Detection(
                COCO_LABELS[class_ids[i]],
                float(scores[i]),
                tuple(float(v) for v in corners[i]),
            )
            for i in np.array(chosen, dtype=int).flatten()
        ]
