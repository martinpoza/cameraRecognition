"""Run a detector trained with camerarec.train."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..types import Detection

INPUT_SIZE = 320


def to_blob(frame: np.ndarray) -> np.ndarray:
    """BGR frame to model input. Training uses this too, so both always match."""
    resized = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    rgb = resized[:, :, ::-1].transpose(2, 0, 1)
    return rgb.astype(np.float32) / 127.5 - 1.0


class CustomDetector:
    def __init__(self, path: Path, min_confidence: float = 0.5):
        self.label = path.stem
        self.min_confidence = min_confidence
        # Read the bytes ourselves so the file can be replaced after retraining.
        self.session = ort.InferenceSession(
            path.read_bytes(), providers=["CPUExecutionProvider"]
        )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        boxes, scores = self.session.run(None, {"image": to_blob(frame)[None]})
        keep = scores >= self.min_confidence
        boxes, scores = boxes[keep].clip(0, 1), scores[keep]
        if not len(scores):
            return []
        boxes = boxes * (width, height, width, height)
        corner_and_size = np.hstack((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]))
        chosen = cv2.dnn.NMSBoxes(
            corner_and_size.tolist(), scores.tolist(), self.min_confidence, 0.45
        )
        return [
            Detection(self.label, float(scores[i]), tuple(float(v) for v in boxes[i]))
            for i in np.array(chosen, dtype=int).flatten()
        ]
