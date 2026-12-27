"""Name hand gestures from 21 points, and notice when one is held."""

from collections.abc import Callable

import numpy as np

from .types import Track

GESTURES = (
    "open hand", "fist", "pointing", "victory", "thumbs up", "thumbs down", "rock", "ok",
)
# (base, middle joint, tip) of the index, middle, ring and little fingers.
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at b, in degrees: 180 is a straight line."""
    u, v = a - b, c - b
    cosine = u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def name_gesture(points: np.ndarray) -> str | None:
    palm = np.linalg.norm(points[9] - points[0])
    if palm < 1e-6:
        return None
    index, middle, ring, little = (
        _angle(points[base], points[joint], points[tip]) > 140
        for base, joint, tip in FINGERS
    )
    extended = (index, middle, ring, little)
    touching = np.linalg.norm(points[4] - points[8]) < 0.35 * palm
    folded = np.linalg.norm(points[8] - points[5]) < 0.4 * palm  # index inside the palm
    if touching and not folded and middle and ring and little:
        return "ok"
    if not any(extended):
        thumb = points[4] - points[2]
        away = np.linalg.norm(points[4] - points[5]) > 0.6 * palm
        if away and _angle(points[2], points[3], points[4]) > 140:
            if thumb[1] < -0.8 * np.linalg.norm(thumb):
                return "thumbs up"
            if thumb[1] > 0.8 * np.linalg.norm(thumb):
                return "thumbs down"
        return "fist"
    return {
        (True, False, False, False): "pointing",
        (True, True, False, False): "victory",
        (True, False, False, True): "rock",
        (True, True, True, True): "open hand",
    }.get(extended)


class GestureControl:
    """Runs the command of a gesture once it has been held for a moment.

    `perform` receives the gesture and returns True if it should run again and again
    while the gesture is held, as for the volume.
    """

    HOLD = 0.8  # seconds before it acts, so passing movements do nothing
    REPEAT = 0.3  # seconds between repetitions while it is held
    GRACE = 0.3  # a misread frame shorter than this does not restart the hold

    def __init__(self, perform: Callable[[str], bool]):
        self.perform = perform
        self._gesture: str | None = None
        self._next = 0.0
        self._seen = 0.0  # when the held gesture was last recognised

    def update(self, gesture: str | None, now: float) -> None:
        if gesture != self._gesture:
            if self._gesture is None or now - self._seen > self.GRACE:
                self._gesture = gesture
                self._next = now + self.HOLD
                self._seen = now
            return
        self._seen = now
        if gesture is not None and now >= self._next:
            self._next = now + self.REPEAT if self.perform(gesture) else float("inf")

    def wait_for_release(self, gesture: str, now: float) -> None:
        """Do nothing until this gesture, already being shown, is shown again."""
        self._gesture, self._seen, self._next = gesture, now, float("inf")


def main_hand(tracks: list[Track]) -> Track | None:
    """The biggest hand, normally the closest. Only this one is obeyed."""
    hands = [t for t in tracks if t.detection.label == "hand"]
    return max(hands, key=lambda t: t.detection.box[3] - t.detection.box[1], default=None)
