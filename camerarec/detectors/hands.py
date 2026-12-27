"""Hands with MediaPipe: find palms, then 21 points on each hand."""

import cv2
import numpy as np

from ..gestures import name_gesture
from ..models import HAND_POINTS, PALMS, require
from ..runtime import load_session
from ..types import Detection

PALM_SIZE, HAND_SIZE = 192, 224
WRIST, MIDDLE_BASE = 0, 2  # among the 7 points that come with each palm


def _anchors() -> np.ndarray:
    """Centres of the grid cells that the palm model predicts from."""
    grids = []
    for cells, repeat in ((24, 2), (12, 6)):
        ys, xs = np.mgrid[:cells, :cells]
        centers = np.stack((xs, ys), axis=-1).reshape(-1, 2)
        grids.append((np.repeat(centers, repeat, axis=0) + 0.5) / cells)
    return np.concatenate(grids)


class HandDetector:
    def __init__(self, min_palm: float = 0.5, min_hand: float = 0.7):
        self.min_palm = min_palm
        self.min_hand = min_hand
        self.anchors = _anchors()
        self.palms = load_session(require(PALMS))
        self.hands = load_session(require(HAND_POINTS))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = []
        for palm in self._find_palms(frame):
            points, score = self._find_points(frame, palm)
            if score < self.min_hand:
                continue
            height, width = frame.shape[:2]
            low, high = points.min(axis=0), points.max(axis=0)
            margin = 0.1 * (high - low).max()
            x1, y1 = np.maximum(low - margin, 0)
            x2, y2 = np.minimum(high + margin, (width, height))
            gesture = name_gesture(points)
            info = {"gesture": gesture} if gesture else {}
            box = (float(x1), float(y1), float(x2), float(y2))
            results.append(Detection("hand", score, box, info, points))
        return results

    def _find_palms(self, frame: np.ndarray) -> list[np.ndarray]:
        """The 7 palm points of each hand, in pixels."""
        height, width = frame.shape[:2]
        scale = PALM_SIZE / max(height, width)
        small = cv2.resize(frame, (round(width * scale), round(height * scale)))
        padded = np.zeros((PALM_SIZE, PALM_SIZE, 3), np.float32)
        padded[: small.shape[0], : small.shape[1]] = small[:, :, ::-1] / 255.0
        raw, logits = self.palms.run(None, {"input_1": padded[None]})
        scores = 1 / (1 + np.exp(-logits[0, :, 0].clip(-50, 50)))
        keep = scores >= self.min_palm
        if not keep.any():
            return []
        raw, scores = raw[0][keep], scores[keep]
        anchors = self.anchors[keep] * PALM_SIZE
        corners = raw[:, :2] + anchors - raw[:, 2:4] / 2
        chosen = cv2.dnn.NMSBoxes(
            np.hstack((corners, raw[:, 2:4])).tolist(), scores.tolist(), self.min_palm, 0.3
        )
        return [
            (raw[i, 4:].reshape(7, 2) + anchors[i]) / scale
            for i in np.array(chosen, dtype=int).flatten()
        ]

    def _find_points(self, frame: np.ndarray, palm: np.ndarray) -> tuple[np.ndarray, float]:
        # Turn the hand upright: from the wrist to the middle finger is "up".
        up = palm[MIDDLE_BASE] - palm[WRIST]
        up = up / max(np.linalg.norm(up), 1e-6)
        axes = np.array([[-up[1], up[0]], -up])  # the picture's right and down
        turned = palm @ axes.T
        low, high = turned.min(axis=0), turned.max(axis=0)
        center = (low + high) / 2 - (0, 0.4 * (high - low)[1])  # include the fingers
        scale = 3 * (high - low).max() / HAND_SIZE

        to_frame = np.zeros((2, 3))
        to_frame[:, :2] = axes.T * scale
        to_frame[:, 2] = center @ axes - to_frame[:, :2] @ np.full(2, HAND_SIZE / 2)
        crop = cv2.warpAffine(
            frame, to_frame, (HAND_SIZE, HAND_SIZE),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        blob = crop[None, :, :, ::-1].astype(np.float32) / 255.0
        points, score = self.hands.run(["Identity", "Identity_1"], {"input_1": blob})
        points = points.reshape(21, 3)[:, :2]
        return points @ to_frame[:, :2].T + to_frame[:, 2], float(score[0, 0])
