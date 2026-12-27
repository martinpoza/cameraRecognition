"""Body pose with RTMPose: 17 points on each person, in COCO order."""

import cv2
import numpy as np

from ..models import RTMPOSE, require
from ..runtime import load_session
from ..types import Detection

WIDTH, HEIGHT = 192, 256
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


class PoseDetector:
    def __init__(self, find_objects, min_point: float = 0.35):
        """`find_objects` returns the objects in a frame, people included."""
        self.find_objects = find_objects
        self.min_point = min_point
        self.session = load_session(require(RTMPOSE))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        people = [d for d in self.find_objects(frame) if d.label == "person"]
        if not people:
            return []
        crops, origins, scales = [], [], []
        for person in people:
            x1, y1, x2, y2 = person.box
            # A little more than the box, in the shape the model expects.
            scale = 1.25 * max((x2 - x1) / WIDTH, (y2 - y1) / HEIGHT, 1e-3)
            origin = np.array(
                [(x1 + x2 - WIDTH * scale) / 2, (y1 + y2 - HEIGHT * scale) / 2]
            )
            matrix = np.array([[scale, 0, origin[0]], [0, scale, origin[1]]])
            crop = cv2.warpAffine(
                frame, matrix, (WIDTH, HEIGHT),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            crops.append(((crop[:, :, ::-1] - MEAN) / STD).transpose(2, 0, 1))
            origins.append(origin)
            scales.append(scale)

        xs, ys = self.session.run(None, {"input": np.stack(crops).astype(np.float32)})
        # Each point is a pair of 1D heatmaps with two bins per pixel.
        points = np.stack((xs.argmax(axis=2), ys.argmax(axis=2)), axis=-1) / 2
        scores = np.minimum(xs.max(axis=2), ys.max(axis=2))
        results = []
        for i, person in enumerate(people):
            found = points[i] * scales[i] + origins[i]
            found[scores[i] < self.min_point] = np.nan
            results.append(
                Detection("person", person.confidence, person.box, points=found)
            )
        return results
