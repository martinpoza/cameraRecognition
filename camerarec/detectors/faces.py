"""Face detection with YuNet. It finds faces; it does not know whose they are."""

import cv2
import numpy as np

from ..models import YUNET, require
from ..types import Detection


class FaceDetector:
    def __init__(self, min_confidence: float = 0.8, max_side: int = 640):
        self.max_side = max_side
        self.net = cv2.FaceDetectorYN.create(
            str(require(YUNET)), "", (320, 320), min_confidence
        )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_side / max(height, width))
        if scale < 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale)
        self.net.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = self.net.detect(frame)
        if faces is None:
            return []

        detections = []
        for face in faces:
            x, y, w, h = face[:4] / scale
            box = (
                float(max(x, 0)),
                float(max(y, 0)),
                float(min(x + w, width)),
                float(min(y + h, height)),
            )
            detections.append(Detection("face", float(face[-1]), box))
        return detections
