"""Draw boxes and information on a frame."""

import cv2
import numpy as np

from .types import Track

FONT = cv2.FONT_HERSHEY_SIMPLEX
# BGR colours; a label always gets the same one.
PALETTE = (
    (80, 200, 255), (120, 220, 120), (255, 170, 90), (200, 130, 255),
    (90, 140, 255), (230, 220, 90), (180, 180, 255), (160, 230, 200),
)


BODY = (
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
)
HAND = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
    (17, 18), (18, 19), (19, 20),
)
BONES = {17: BODY, 21: HAND}


def color_for(label: str) -> tuple[int, int, int]:
    return PALETTE[sum(label.encode()) % len(PALETTE)]


def draw_tracks(frame: np.ndarray, tracks: list[Track]) -> None:
    for track in tracks:
        detection = track.detection
        lines = [
            f"{detection.label} #{track.id}",
            f"{detection.confidence:.0%}  {track.age:.0f}s",
            *(f"{key}: {value}" for key, value in detection.info.items()),
        ]
        color = color_for(detection.label)
        if detection.points is not None:
            _draw_points(frame, detection.points, color)
        _draw_box(frame, detection.box, lines, color)


def draw_status(frame: np.ndarray, text: str) -> None:
    height = frame.shape[0]
    width = cv2.getTextSize(text, FONT, 0.5, 1)[0][0]
    cv2.rectangle(frame, (0, height - 26), (width + 20, height), (20, 20, 20), cv2.FILLED)
    cv2.putText(frame, text, (10, height - 9), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_points(frame: np.ndarray, points: np.ndarray, color) -> None:
    visible = ~np.isnan(points[:, 0])
    pixels = np.nan_to_num(points).astype(int).tolist()
    for a, b in BONES[len(points)]:
        if visible[a] and visible[b]:
            cv2.line(frame, pixels[a], pixels[b], color, 2, cv2.LINE_AA)
    for point, seen in zip(pixels, visible):
        if seen:
            cv2.circle(frame, point, 3, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)


def _draw_box(frame, box, lines, color) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    # Thick corners.
    corner = max(8, min(x2 - x1, y2 - y1) // 5)
    for x, dx in ((x1, corner), (x2, -corner)):
        for y, dy in ((y1, corner), (y2, -corner)):
            cv2.line(frame, (x, y), (x + dx, y), color, 3, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + dy), color, 3, cv2.LINE_AA)

    # Info panel: above the box, or inside it when there is no room above.
    line_height, pad = 17, 5
    panel_w = max(cv2.getTextSize(t, FONT, 0.45, 1)[0][0] for t in lines) + 2 * pad
    panel_h = line_height * len(lines) + pad
    left = max(0, min(x1, frame.shape[1] - panel_w))
    top = y1 - panel_h - 3 if y1 - panel_h - 3 >= 0 else y1 + 3
    cv2.rectangle(frame, (left, top), (left + panel_w, top + panel_h), color, cv2.FILLED)
    for i, text in enumerate(lines):
        baseline = (left + pad, top + line_height * (i + 1) - 3)
        cv2.putText(frame, text, baseline, FONT, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
