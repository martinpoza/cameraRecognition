"""Give detections stable ids by matching overlapping boxes between frames."""

from .types import Box, Detection, Track


def iou(a: Box, b: Box) -> float:
    """Overlap of two boxes: 0 is none, 1 is identical."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


class IouTracker:
    def __init__(self, min_iou: float = 0.3, min_hits: int = 2, max_missed: int = 10):
        self.min_iou = min_iou
        self.min_hits = min_hits
        self.max_missed = max_missed
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, detections: list[Detection], now: float) -> list[Track]:
        """Return the tracks visible in this frame. `now` is in seconds."""
        pairs = sorted(
            (
                (iou(track.detection.box, detection.box), t, d)
                for t, track in enumerate(self.tracks)
                for d, detection in enumerate(detections)
                if track.detection.label == detection.label
            ),
            reverse=True,
        )
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for overlap, t, d in pairs:
            if overlap < self.min_iou:
                break
            if t in used_tracks or d in used_detections:
                continue
            used_tracks.add(t)
            used_detections.add(d)
            track = self.tracks[t]
            track.detection = detections[d]
            track.last_seen = now
            track.hits += 1
            track.missed = 0

        for t, track in enumerate(self.tracks):
            if t not in used_tracks:
                track.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        for d, detection in enumerate(detections):
            if d not in used_detections:
                self.tracks.append(Track(self._next_id, detection, now, now))
                self._next_id += 1

        return [t for t in self.tracks if t.missed == 0 and t.hits >= self.min_hits]
