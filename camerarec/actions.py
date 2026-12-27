"""Describe what each person is doing, from their body points over time."""

from collections import deque

import numpy as np

from .types import Track

NOSE = 0
SHOULDERS, ELBOWS, WRISTS = (5, 6), (7, 8), (9, 10)
HIPS, KNEES, ANKLES = (11, 12), (13, 14), (15, 16)
WINDOW = 1.5  # seconds of movement to look at


def _middle(points: np.ndarray, pair: tuple[int, int]) -> np.ndarray:
    """Centre of the points that are visible, or NaN if neither is."""
    seen = points[list(pair)]
    seen = seen[~np.isnan(seen[:, 0])]
    return seen.mean(axis=0) if len(seen) else np.full(2, np.nan)


def posture(points: np.ndarray) -> str | None:
    """Standing or sitting. None when the legs are not visible."""
    hip, knee, ankle = (_middle(points, pair) for pair in (HIPS, KNEES, ANKLES))
    thigh, shin = knee[1] - hip[1], ankle[1] - knee[1]
    if np.isnan(thigh + shin) or shin <= 0:
        return None
    # Sitting, the thighs point forwards, so they look short from top to bottom.
    return "sitting" if thigh < 0.5 * shin else "standing"


def raised_hands(points: np.ndarray) -> list[int]:
    """Which hands (0 or 1) are above the shoulders, with the forearm up."""
    return [
        side
        for side in (0, 1)
        if points[WRISTS[side]][1] < points[SHOULDERS[side]][1]
        and points[WRISTS[side]][1] < points[ELBOWS[side]][1]
    ]


def _swings(values: list[float], size: float) -> int:
    """How many times a value changes direction, ignoring moves below `size`."""
    turns, direction, extreme = 0, 0, values[0]
    for value in values:
        if direction >= 0 and value < extreme - size:
            turns += direction != 0
            direction, extreme = -1, value
        elif direction <= 0 and value > extreme + size:
            turns += direction != 0
            direction, extreme = 1, value
        elif (value - extreme) * direction > 0:
            extreme = value
    return turns


class ActionReader:
    def __init__(self):
        self._history: dict[int, deque] = {}

    def update(self, tracks: list[Track], now: float) -> None:
        """Add an "action" line to every person whose pose is known."""
        people = [t for t in tracks if t.detection.label == "person"
                  and t.detection.points is not None]
        for track in people:
            history = self._history.setdefault(track.id, deque())
            history.append((now, track.detection.points))
            while now - history[0][0] > WINDOW:
                history.popleft()
            action = self._describe([points for _, points in history],
                                    now - history[0][0])
            if action:
                track.detection.info["action"] = action
        self._history = {
            key: history for key, history in self._history.items()
            if now - history[-1][0] <= WINDOW
        }

    def _describe(self, history: list[np.ndarray], seconds: float) -> str | None:
        points = history[-1]
        shoulders = np.linalg.norm(points[SHOULDERS[0]] - points[SHOULDERS[1]])
        torso = np.linalg.norm(_middle(points, SHOULDERS) - _middle(points, HIPS))
        # Turned sideways the shoulders overlap, so the torso is a better size.
        size = np.nanmax([shoulders, 0.7 * torso, 1.0])

        up = raised_hands(points)
        for side in up:
            offsets = [p[WRISTS[side]][0] - p[ELBOWS[side]][0] for p in history]
            offsets = [value for value in offsets if not np.isnan(value)]
            if len(offsets) >= 4 and _swings(offsets, 0.15 * size) >= 2:
                return "waving"
        if len(up) == 2:
            return "hands up"
        if up:
            return "hand raised"
        stance = posture(points)
        if stance == "standing" and seconds > 0.5:
            moved = _middle(points, HIPS)[0] - _middle(history[0], HIPS)[0]
            if abs(moved) / seconds > 0.6 * size:
                return "walking"
        return stance
