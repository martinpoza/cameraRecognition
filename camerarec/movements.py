"""Hand movements, such as a swipe or closing the hand: find them and compare them.

A movement starts when the hand moves and ends when it is still again or leaves. It is kept
as STEPS moments, each with where the hand was and the shape of its fingers. Two movements
are compared with dynamic time warping, so one can be faster than the other.
"""

import numpy as np

from .gestures import distances, normalize

STEPS = 16
PALM = [0, 5, 9, 13, 17]


class MovementReader:
    """Follows one hand and returns each movement when it ends."""

    WINDOW = 0.25  # seconds over which a change is measured, whatever the frame rate
    START, STOP = 0.4, 0.3  # change that starts a movement, and that keeps it going
    STILL = 0.2  # seconds without moving that end it
    GAP = 0.35  # the hand can be lost this long, as fast hands are blurred
    SHORTEST, LONGEST = 0.15, 3.5

    def __init__(self):
        self._frames: list[tuple] = []  # time, center, palm size, shape
        self._start: float | None = None
        self._last_change = 0.0
        self._too_long = False

    @property
    def active(self) -> bool:
        return self._start is not None

    @property
    def trail(self) -> np.ndarray:
        """Where the hand has been during this movement, in pixels."""
        if self._start is None:
            return np.zeros((0, 2))
        return np.array([f[1] for f in self._frames if f[0] >= self._start]).reshape(-1, 2)

    def update(self, points: np.ndarray | None, now: float) -> np.ndarray | None:
        if points is None:
            if self._frames and now - self._frames[-1][0] > self.GAP:
                movement = self._finish(self._frames[-1][0])
                self._frames = []
                return movement
            return None
        size = max(np.linalg.norm(points[9] - points[0]), 1e-6)
        self._frames.append((now, points[PALM].mean(axis=0), size, normalize(points)))
        self._frames = [f for f in self._frames if now - f[0] <= self.LONGEST + 1]
        before = [f for f in self._frames if f[0] <= now - self.WINDOW]
        if not before:
            return None
        change = _change(before[-1], self._frames[-1])
        if self._start is None:
            if change > self.START:
                self._start, self._last_change = before[-1][0], now
        elif change > self.STOP:
            self._last_change = now
            self._too_long |= now - self._start > self.LONGEST
        elif now - self._last_change >= self.STILL:
            return self._finish(self._last_change)
        return None

    def _finish(self, end: float) -> np.ndarray | None:
        start, too_long = self._start, self._too_long
        self._start, self._too_long = None, False
        if start is None or too_long or end - start < self.SHORTEST:
            return None
        frames = [f for f in self._frames if start <= f[0] <= end]
        if len(frames) < 4 or max(_change(frames[0], f) for f in frames) < 0.6:
            return None
        return _describe(frames)


def _change(a: tuple, b: tuple) -> float:
    """How far the hand went, in palms, plus how much its shape changed.

    Fingers that open or close change less than a hand that travels, so they weigh more.
    """
    travel = np.linalg.norm(b[1] - a[1]) / min(a[2], b[2])
    return float(travel + 2.2 * distances(b[3], a[3][None])[0])


def _describe(frames: list[tuple]) -> np.ndarray:
    """STEPS x 22 x 2: the position of the hand, then its 21 points."""
    times = np.array([f[0] for f in frames])
    path = np.array([f[1] for f in frames]) / np.median([f[2] for f in frames])
    path = path - path.mean(axis=0)
    # Long and short swipes are the same, but trembling must not become a long one.
    path /= max(np.linalg.norm(np.ptp(path, axis=0)), 1)
    values = np.concatenate((path[:, None], np.array([f[3] for f in frames])), axis=1)
    moments = np.linspace(times[0], times[-1], STEPS)
    columns = [np.interp(moments, times, column) for column in values.reshape(len(times), -1).T]
    return np.array(columns).T.reshape(STEPS, 22, 2)


def difference(a: np.ndarray, b: np.ndarray) -> float:
    """0 is identical. The path counts more than the fingers."""
    path = np.linalg.norm(a[:, None, 0] - b[None, :, 0], axis=2)
    shape = np.sqrt(((a[:, None, 1:] - b[None, :, 1:]) ** 2).sum(axis=3).mean(axis=2))
    cost = np.hypot(1.5 * path, shape).tolist()
    # Dynamic time warping: the cheapest way to walk through both at once.
    band, far = STEPS // 4, float("inf")
    total = [[far] * (STEPS + 1) for _ in range(STEPS + 1)]
    total[0][0] = 0.0
    for i in range(1, STEPS + 1):
        for j in range(max(1, i - band), min(STEPS, i + band) + 1):
            best = min(total[i - 1][j - 1], total[i - 1][j], total[i][j - 1])
            total[i][j] = cost[i - 1][j - 1] + best
    return total[STEPS][STEPS] / STEPS


def tolerance(examples: np.ndarray) -> float:
    """How different a movement may be: more if the user's own repetitions vary more."""
    closest = [
        min(difference(a, b) for m, b in enumerate(examples) if m != n)
        for n, a in enumerate(examples)
    ] if len(examples) > 1 else [0.0]
    return float(np.clip(1.5 * max(closest), 0.32, 0.48))
