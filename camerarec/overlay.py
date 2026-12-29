"""Draw boxes and information on a frame.

`scale` is how much bigger the frame is than the one that was searched. Lines and letters
grow with it, so the drawings look the same but sharper.
"""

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


def draw_tracks(frame: np.ndarray, tracks: list[Track], scale: float = 1.0) -> None:
    for track in tracks:
        detection = track.detection
        lines = [
            f"{detection.label} #{track.id}",
            f"{detection.confidence:.0%}  {track.age:.0f}s",
            *(f"{key}: {value}" for key, value in detection.info.items()),
        ]
        color = color_for(detection.label)
        if detection.points is not None:
            _draw_points(frame, detection.points * scale, color, scale)
        _draw_box(frame, [v * scale for v in detection.box], lines, color, scale)


def draw_hold(frame: np.ndarray, track: Track, progress: float, scale: float = 1.0) -> None:
    """A ring around the hand that closes while a command is being held."""
    points = track.detection.points * scale
    center = points.mean(axis=0)
    radius = round(np.linalg.norm(points - center, axis=1).max() + 14 * scale)
    middle = tuple(int(v) for v in center)
    white = (255, 255, 255)
    cv2.circle(frame, middle, radius, white, round(scale), cv2.LINE_AA)
    cv2.ellipse(
        frame, middle, (radius, radius), -90, 0, 360 * progress, white,
        round(4 * scale), cv2.LINE_AA,
    )


def draw_trail(frame: np.ndarray, trail: np.ndarray, scale: float = 1.0) -> None:
    """The path of a hand that is moving, thicker towards where it is now."""
    pixels = (trail * scale).round().astype(int).tolist()
    for n, (a, b) in enumerate(zip(pixels, pixels[1:]), start=1):
        width = max(1, round(6 * scale * n / len(pixels)))
        cv2.line(frame, a, b, color_for("hand"), width, cv2.LINE_AA)


def draw_zones(frame: np.ndarray, zones: list[dict], active: set[str], scale: float = 1.0) -> None:
    """Areas and lines, with their counts. The active ones, where something just happened, glow."""
    size = frame.shape[1::-1]
    for zone in zones:
        color = color_for(zone["label"])
        points = (np.array(zone["points"]) * size).round().astype(np.int32)
        glow = zone["name"] in active
        if zone["kind"] == "area":
            x, y, w, h = cv2.boundingRect(points)
            part = frame[y : y + h, x : x + w]
            filled = cv2.fillPoly(part.copy(), [points - (x, y)], color)
            part[:] = cv2.addWeighted(filled, 0.4 if glow else 0.12, part, 0.6 if glow else 0.88, 0)
            text = f"{zone['name']}: {zone['inside']}"
            left, top = points[points.sum(axis=1).argmin()]
        else:
            start, end = points
            middle, along = (start + end) / 2, end - start
            towards = np.array((-along[1], along[0])) / max(1, np.linalg.norm(along))
            tip = (middle + towards * 28 * scale).round().astype(int)
            cv2.arrowedLine(
                frame, tuple(map(int, middle)), tuple(map(int, tip)), color,
                round(2 * scale), cv2.LINE_AA, tipLength=0.35,
            )
            text = f"{zone['name']}: {zone['in']} in, {zone['out']} out"
            left, top = start
        width = round((4 if glow else 2) * scale)
        cv2.polylines(frame, [points], zone["kind"] == "area", color, width, cv2.LINE_AA)
        letters, weight, pad = 0.45 * scale, max(1, int(scale)), round(5 * scale)
        (w, h), _ = cv2.getTextSize(text, FONT, letters, weight)
        left = max(0, min(int(left), size[0] - w - 2 * pad))
        top = max(0, min(int(top), size[1] - h - 2 * pad))
        corner = (left + w + 2 * pad, top + h + 2 * pad)
        cv2.rectangle(frame, (left, top), corner, (20, 20, 20), cv2.FILLED)
        cv2.putText(frame, text, (left + pad, top + h + pad), FONT, letters, color, weight, cv2.LINE_AA)


def draw_status(frame: np.ndarray, text: str) -> None:
    height = frame.shape[0]
    width = cv2.getTextSize(text, FONT, 0.5, 1)[0][0]
    cv2.rectangle(frame, (0, height - 26), (width + 20, height), (20, 20, 20), cv2.FILLED)
    cv2.putText(frame, text, (10, height - 9), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_points(frame: np.ndarray, points: np.ndarray, color, scale: float) -> None:
    visible = ~np.isnan(points[:, 0])
    pixels = np.nan_to_num(points).astype(int).tolist()
    for a, b in BONES[len(points)]:
        if visible[a] and visible[b]:
            cv2.line(frame, pixels[a], pixels[b], color, round(2 * scale), cv2.LINE_AA)
    for point, seen in zip(pixels, visible):
        if seen:
            cv2.circle(frame, point, round(3 * scale), (255, 255, 255), cv2.FILLED, cv2.LINE_AA)


def _draw_box(frame, box, lines, color, scale: float) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, round(scale), cv2.LINE_AA)

    # Thick corners.
    corner = max(round(8 * scale), min(x2 - x1, y2 - y1) // 5)
    thick = round(3 * scale)
    for x, dx in ((x1, corner), (x2, -corner)):
        for y, dy in ((y1, corner), (y2, -corner)):
            cv2.line(frame, (x, y), (x + dx, y), color, thick, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + dy), color, thick, cv2.LINE_AA)

    # Info panel: above the box, or inside it when there is no room above.
    line_height, pad, gap = round(17 * scale), round(5 * scale), round(3 * scale)
    size, weight = 0.45 * scale, max(1, int(scale))
    panel_w = max(cv2.getTextSize(t, FONT, size, weight)[0][0] for t in lines) + 2 * pad
    panel_h = line_height * len(lines) + pad
    left = max(0, min(x1, frame.shape[1] - panel_w))
    top = y1 - panel_h - gap if y1 - panel_h - gap >= 0 else y1 + gap
    cv2.rectangle(frame, (left, top), (left + panel_w, top + panel_h), color, cv2.FILLED)
    for i, text in enumerate(lines):
        baseline = (left + pad, top + line_height * (i + 1) - gap)
        cv2.putText(frame, text, baseline, FONT, size, (20, 20, 20), weight, cv2.LINE_AA)
