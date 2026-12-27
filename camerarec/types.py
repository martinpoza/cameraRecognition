"""Data shared by every stage of the pipeline."""

from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass
class Detection:
    """One thing found in one frame."""

    label: str
    confidence: float
    box: Box
    # Extra lines shown next to the box, e.g. {"name": "Ana"}.
    info: dict[str, str] = field(default_factory=dict)
    # Body (17) or hand (21) points as rows of x, y. NaN when a point is not visible.
    points: np.ndarray | None = None


@dataclass
class Track:
    """The same thing followed across frames, with a stable id."""

    id: int
    detection: Detection
    first_seen: float
    last_seen: float
    hits: int = 1
    missed: int = 0

    @property
    def age(self) -> float:
        return self.last_seen - self.first_seen
