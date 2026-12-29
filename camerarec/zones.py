"""Zones: areas and lines on the picture that notice what goes in and out.

Points go from 0 to 1, so a zone stays in place if the size of the picture changes. A thing
is where the middle of its box is.
"""

import json
import threading
from collections import Counter, deque
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np

from .commands import check_command_name

SETTLE = 2.0  # after starting, what is already there has not "entered"
ENTER = 0.4  # how long a change must last to count, so one odd picture does not
LEAVE = 1.5  # longer, as things that are still there are sometimes missed
MARGIN = 0.02  # how far past a line something must go, so trembling on it does not count
FORGET = 5.0  # seconds without seeing something before forgetting its side of the line
RECENT = 20  # events of each zone shown on the page


def check_zone(data: dict) -> dict:
    """Return a clean copy without its action, or raise ValueError saying what is wrong."""
    kind, when, label = data.get("kind"), data.get("when"), data.get("label")
    if kind not in ("area", "line") or when not in ("in", "out", "both"):
        raise ValueError("Choose an area or a line, and when it should tell you")
    if not isinstance(label, str) or not label:
        raise ValueError("Choose what to watch for")
    try:
        points = np.array(data.get("points"), float).reshape(-1, 2)
    except (TypeError, ValueError):
        raise ValueError("Draw the zone on the picture") from None
    right_count = len(points) == 2 if kind == "line" else 3 <= len(points) <= 12
    if not right_count or not ((points >= 0) & (points <= 1)).all():  # also refuses NaN
        raise ValueError("Draw the zone on the picture")
    if kind == "line":
        big_enough = np.linalg.norm(points[1] - points[0]) >= 0.05
    else:
        big_enough = cv2.contourArea(points.astype(np.float32)) >= 0.001
    if not big_enough:
        raise ValueError("The zone is too small. Draw it bigger")
    return {
        "name": check_command_name(str(data.get("name", ""))),
        "kind": kind, "points": points.round(4).tolist(), "label": label, "when": when,
    }


class AreaWatch:
    """Counts what is inside. It ignores ids, which can change when something is hidden."""

    def __init__(self, points: list):
        self.shape = np.array(points, np.float32)
        self.inside = 0
        self._started: float | None = None
        self._change: tuple[int, float] | None = None  # the new count, and since when

    def update(self, places: dict[int, np.ndarray], now: float) -> list[str]:
        count = sum(
            cv2.pointPolygonTest(self.shape, tuple(map(float, p)), False) >= 0
            for p in places.values()
        )
        if self._started is None:
            self._started = now
        if now - self._started < SETTLE:
            self.inside = max(self.inside, count)
            return []
        if count == self.inside:
            self._change = None
            return []
        more = count > self.inside
        if self._change is None or (self._change[0] > self.inside) != more:
            self._change = (count, now)
        # Only the part of the change that lasted all this time counts.
        nearest = (min if more else max)(self._change[0], count)
        self._change = (nearest, self._change[1])
        if now - self._change[1] < (ENTER if more else LEAVE):
            return []
        events = ["in" if more else "out"] * abs(nearest - self.inside)
        self.inside, self._change = nearest, None
        return events


class LineWatch:
    """Notices what crosses from one side to the other, following ids."""

    inside = 0

    def __init__(self, points: list):
        self.start, end = np.array(points, float)
        self.along = end - self.start
        self.length = np.linalg.norm(self.along)
        self._last: dict[int, tuple[np.ndarray, float, float]] = {}  # id: place, side, time

    def update(self, places: dict[int, np.ndarray], now: float) -> list[str]:
        events = []
        for key, place in places.items():
            offset = place - self.start
            side = (self.along[0] * offset[1] - self.along[1] * offset[0]) / self.length
            if abs(side) < MARGIN:
                if key in self._last:
                    self._last[key] = (*self._last[key][:2], now)
                continue
            if key in self._last:
                before, old_side, _ = self._last[key]
                if old_side * side < 0:
                    crossing = before + (place - before) * old_side / (old_side - side)
                    if 0 <= (crossing - self.start) @ self.along / self.length**2 <= 1:
                        events.append("in" if side > 0 else "out")
            self._last[key] = (place, side, now)
        self._last = {k: v for k, v in self._last.items() if now - v[2] < FORGET}
        return events


class ZoneBook:
    """All zones and what happened in them. Only text is saved, never pictures."""

    def __init__(self, folder: Path):
        self.path = folder / "zones.json"
        self.history = folder / "zone-events.jsonl"
        self._lock = threading.RLock()
        self.zones: dict[str, dict] = {}
        self._watches: dict[str, AreaWatch | LineWatch] = {}
        self._recent: dict[str, deque] = {}
        self._today = date.today().isoformat()
        self._totals: Counter = Counter()  # (zone, "in" or "out"): times today
        if self.path.exists():
            self.zones = {z["name"]: z for z in json.loads(self.path.read_text("utf-8"))}
        for event in self._read_history():
            self._count(event)

    def save(self, zone: dict, replace: bool) -> None:
        name = zone["name"]
        with self._lock:
            if not replace and name in self.zones:
                raise ValueError(f"There is already a zone called '{name}'")
            self._write(self.zones | {name: zone})
            self._watches.pop(name, None)

    def delete(self, name: str) -> None:
        """Remove a zone and its history."""
        with self._lock:
            if name not in self.zones:
                raise ValueError("Unknown zone")
            self._write({n: z for n, z in self.zones.items() if n != name})
            self._watches.pop(name, None)
            self.clear(name)

    def clear(self, name: str) -> None:
        """Forget what happened in a zone."""
        with self._lock:
            kept = [e for e in self._read_history() if e["zone"] != name]
            if self.history.exists():
                self.history.write_text("".join(map(_line, kept)), "utf-8")
            self._recent.pop(name, None)
            self._totals = Counter({k: n for k, n in self._totals.items() if k[0] != name})

    def restart(self) -> None:
        """The picture starts again, perhaps from another camera."""
        with self._lock:
            self._watches.clear()

    def update(self, tracks: list, looking_for, size: tuple, now: float) -> list[tuple]:
        """Return (zone, "in" or "out") for each thing that happened in this picture.

        `looking_for(label)` says if anything is detecting it: nothing "leaves" when its
        detector is turned off.
        """
        happened = []
        with self._lock:
            for name, zone in self.zones.items():
                if not looking_for(zone["label"]):
                    self._watches.pop(name, None)
                    continue
                if name not in self._watches:
                    kind = AreaWatch if zone["kind"] == "area" else LineWatch
                    self._watches[name] = kind(zone["points"])
                places = {
                    t.id: (np.array(t.detection.box).reshape(2, 2).mean(axis=0)) / size
                    for t in tracks if t.detection.label == zone["label"]
                }
                happened += [(zone, what) for what in self._watches[name].update(places, now)]
            for zone, what in happened:
                self._count(event := {
                    "at": datetime.now().isoformat(timespec="seconds"),
                    "zone": zone["name"], "label": zone["label"], "what": what,
                })
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.history.open("a", encoding="utf-8") as file:
                    file.write(_line(event))
        return happened

    def describe_all(self) -> list[dict]:
        with self._lock:
            self._new_day()
            return [
                zone | {
                    "watching": name in self._watches,
                    "inside": self._watches[name].inside if name in self._watches else 0,
                    "in": self._totals[name, "in"], "out": self._totals[name, "out"],
                    "recent": [
                        {k: e[k] for k in ("at", "label", "what")}
                        for e in reversed(self._recent.get(name, ()))
                    ],
                }
                for name, zone in sorted(self.zones.items())
            ]

    def _new_day(self) -> None:
        if self._today != (today := date.today().isoformat()):
            self._today = today
            self._totals.clear()

    def _count(self, event: dict) -> None:
        self._new_day()
        self._recent.setdefault(event["zone"], deque(maxlen=RECENT)).append(event)
        if event["at"].startswith(self._today):
            self._totals[event["zone"], event["what"]] += 1

    def _read_history(self) -> list[dict]:
        if not self.history.exists():
            return []
        events = []
        for line in self.history.read_text("utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:  # cut short, such as by a power cut
                continue
        return events

    def _write(self, zones: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(list(zones.values())), "utf-8")
        temporary.replace(self.path)
        self.zones = zones


def _line(event: dict) -> str:
    return json.dumps(event) + "\n"
