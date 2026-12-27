"""Name hand gestures from 21 points, and use them to control the computer."""

import sys
from collections.abc import Callable

import numpy as np

from .types import Track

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


def press_volume_key(up: bool) -> None:
    if sys.platform == "win32":
        import ctypes

        key = 0xAF if up else 0xAE  # the keyboard's volume keys
        ctypes.windll.user32.keybd_event(key, 0, 0, 0)
        ctypes.windll.user32.keybd_event(key, 0, 2, 0)


class GestureControl:
    """Thumbs up or down changes the volume; victory takes a photo.

    A gesture has to be held for a moment, so passing movements do nothing.
    """

    HOLD = 0.8  # seconds before it acts
    REPEAT = 0.3  # seconds between volume steps while it is held
    GRACE = 0.3  # a misread frame shorter than this does not restart the hold

    def __init__(
        self,
        take_photo: Callable[[], None],
        change_volume: Callable[[bool], None] = press_volume_key,
    ):
        self.take_photo = take_photo
        self.change_volume = change_volume
        self._gesture: str | None = None
        self._next = 0.0
        self._seen = 0.0  # when the held gesture was last recognised

    def update(self, tracks: list[Track], now: float) -> None:
        hands = [t for t in tracks if t.detection.label == "hand"]
        # Only the biggest hand, normally the closest, is obeyed.
        hand = max(hands, key=lambda t: t.detection.box[3] - t.detection.box[1], default=None)
        gesture = hand.detection.info.get("gesture") if hand else None
        if gesture != self._gesture:
            if self._gesture is None or now - self._seen > self.GRACE:
                self._gesture = gesture
                self._next = now + self.HOLD
                self._seen = now
            return
        self._seen = now
        if now >= self._next:
            if gesture in ("thumbs up", "thumbs down"):
                self.change_volume(gesture == "thumbs up")
                self._next = now + self.REPEAT
            elif gesture == "victory":
                self.take_photo()
                self._next = float("inf")  # one photo each time it is shown
