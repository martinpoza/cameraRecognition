"""Draw what was found on a frame, in close shades of ember.

The finger colours and the letters are the same as on the web page (static/style.css).
"""

import os
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from .types import Track

FONT = cv2.FONT_HERSHEY_SIMPLEX
# BGR, as OpenCV expects.
WHITE, INK, SOFT = (238, 246, 255), (6, 7, 8), (160, 180, 205)
EMBER = (43, 106, 255)
FINGERS = (31, 90, 255), (52, 116, 255), (86, 145, 255), (124, 171, 255), (38, 100, 234)
THUMB, INDEX, MIDDLE, RING, _ = FINGERS
HAND = (
    (WHITE, ((0, 1), (1, 5), (5, 9), (9, 13), (13, 17), (17, 0))),
    *(
        (color, tuple((first + i, first + i + 1) for i in range(3)))
        for color, first in zip(FINGERS, (1, 5, 9, 13, 17))
    ),
)
BODY = (
    (WHITE, ((0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 11), (6, 12), (11, 12))),
    (THUMB, ((5, 7), (7, 9))),
    (RING, ((6, 8), (8, 10))),
    (INDEX, ((11, 13), (13, 15))),
    (MIDDLE, ((12, 14), (14, 16))),
)
BONES = {17: BODY, 21: HAND}


def draw_tracks(frame: np.ndarray, tracks: list[Track], scale: float = 1.0) -> None:
    """`scale` is how much bigger this frame is than the one that was searched."""
    # Lines and letters grow with the picture, so they look the same at any size.
    unit = max(frame.shape[1] / 640, 0.75)
    for track in tracks:
        detection = track.detection
        x1, y1, x2, y2 = (round(v * scale) for v in detection.box)
        if detection.points is None:
            _draw_corners(frame, (x1, y1, x2, y2), unit)
        else:
            _draw_points(frame, detection.points * scale, unit)
        # What it is doing matters more than what it is.
        doing = detection.info.get("gesture") or detection.info.get("action")
        name = doing or detection.label
        _draw_label(frame, name, f"{detection.confidence:.0%}", x1, y1, unit)


def draw_hold(frame: np.ndarray, track: Track, progress: float, scale: float = 1.0) -> None:
    """A ring around the hand that closes while a command is being held."""
    unit = max(frame.shape[1] / 640, 0.75)
    points = track.detection.points * scale
    center = points.mean(axis=0)
    radius = round(np.linalg.norm(points - center, axis=1).max() + 14 * unit)
    middle = tuple(int(v) for v in center)
    cv2.circle(frame, middle, radius, WHITE, round(unit), cv2.LINE_AA)
    cv2.ellipse(
        frame, middle, (radius, radius), -90, 0, 360 * progress, WHITE,
        round(5 * unit), cv2.LINE_AA,
    )


def draw_trail(frame: np.ndarray, trail: np.ndarray, scale: float = 1.0) -> None:
    """The path of a hand that is moving, thicker towards where it is now."""
    unit = max(frame.shape[1] / 640, 0.75)
    pixels = (trail * scale).round().astype(int).tolist()
    for n, (a, b) in enumerate(zip(pixels, pixels[1:]), start=1):
        width = max(1, round(9 * unit * n / len(pixels)))
        cv2.line(frame, a, b, EMBER, width, cv2.LINE_AA)


def draw_status(frame: np.ndarray, text: str) -> None:
    height = frame.shape[0]
    width = cv2.getTextSize(text, FONT, 0.5, 1)[0][0]
    cv2.rectangle(frame, (0, height - 26), (width + 20, height), INK, cv2.FILLED)
    cv2.putText(frame, text, (10, height - 9), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


def _draw_points(frame: np.ndarray, points: np.ndarray, unit: float) -> None:
    visible = ~np.isnan(points[:, 0])
    pixels = np.nan_to_num(points).round().astype(int).tolist()
    bones = [
        (pixels[a], pixels[b], color)
        for color, pairs in BONES[len(points)]
        for a, b in pairs
        if visible[a] and visible[b]
    ]
    if not bones:
        return
    # A glow first: also what makes the light lines visible on a light background.
    reach = round(9 * unit)
    ends = np.array([end for a, b, _ in bones for end in (a, b)])
    x1, y1 = np.maximum(ends.min(axis=0) - reach, 0)
    x2, y2 = ends.max(axis=0) + reach
    area = frame[y1:y2, x1:x2]
    if area.size:
        glow = area.copy()
        for a, b, _ in bones:
            shifted = [(int(x - x1), int(y - y1)) for x, y in (a, b)]
            cv2.line(glow, *shifted, EMBER, round(11 * unit), cv2.LINE_AA)
        cv2.addWeighted(glow, 0.45, area, 0.55, 0, dst=area)
    for a, b, _ in bones:
        cv2.line(frame, a, b, INK, round(4 * unit), cv2.LINE_AA)
    for a, b, color in bones:
        cv2.line(frame, a, b, color, round(2.2 * unit), cv2.LINE_AA)
    for point, seen in zip(pixels, visible):
        if seen:
            cv2.circle(frame, point, round(2.9 * unit), INK, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, point, round(2.2 * unit), WHITE, cv2.FILLED, cv2.LINE_AA)


def _draw_corners(frame: np.ndarray, box, unit: float) -> None:
    x1, y1, x2, y2 = box
    length = round(max(8 * unit, min(x2 - x1, y2 - y1) / 7))
    for color, width in ((INK, 4), (WHITE, 2)):
        for x, dx in ((x1, length), (x2, -length)):
            for y, dy in ((y1, length), (y2, -length)):
                corner = np.array([(x + dx, y), (x, y), (x, y + dy)])
                cv2.polylines(frame, [corner], False, color, round(width * unit), cv2.LINE_AA)


@cache
def _letters() -> cv2.FontFace:
    """Eras, which comes with Office, or the letters built into OpenCV."""
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "ERASMD.TTF"
    return cv2.FontFace(str(path)) if path.exists() else cv2.FontFace()


def _draw_label(frame, name: str, detail: str, left: int, top: int, unit: float) -> None:
    size, small, pad = round(16 * unit), round(12 * unit), round(8 * unit)
    letters = _letters()

    def width_of(text: str, pixels: int) -> int:
        return cv2.getTextSize((0, 0), text, (0, 0), letters, pixels)[2]

    name_width = width_of(name, size)
    width, height = name_width + width_of(detail, small) + 3 * pad, round(25 * unit)
    x = max(0, min(left, frame.shape[1] - width))
    y = max(0, top - height - round(6 * unit))
    area = frame[y : y + height, x : x + width]
    if not area.size:
        return
    area[:] = (area * 0.15 + np.array(INK) * 0.85).astype(np.uint8)
    baseline = y + height - round(8 * unit)
    cv2.putText(frame, name, (x + pad, baseline), WHITE, letters, size)
    cv2.putText(frame, detail, (x + 2 * pad + name_width, baseline), SOFT, letters, small)
