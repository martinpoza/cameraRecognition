"""Commands: hand poses, built in or recorded by the user, and what each one does."""

import json
import re
import threading
from pathlib import Path

import numpy as np

from .gestures import GESTURES, example, name_gesture

LIMIT = 0.3  # how different a hand may be from the recorded ones; see distances()
_SAFE_NAME = re.compile(r"[a-z0-9][a-z0-9 _-]{0,29}")
NOTHING = {"kind": "none", "value": ""}
DEFAULT_ACTIONS = {
    "thumbs up": {"kind": "volume", "value": "up"},
    "thumbs down": {"kind": "volume", "value": "down"},
    "victory": {"kind": "photo", "value": ""},
}


def check_command_name(name: str) -> str:
    if not _SAFE_NAME.fullmatch(name):
        raise ValueError("Use only lowercase letters, numbers, spaces, - and _ in names")
    return name


def normalize(points: np.ndarray) -> np.ndarray:
    """Remove where the hand is and how big it looks. Its direction is kept."""
    centered = points - points.mean(axis=0)
    return centered / max(np.sqrt((centered**2).sum(axis=1).mean()), 1e-6)


def distances(pose: np.ndarray, examples: np.ndarray) -> np.ndarray:
    """0 is identical. On real hands the same pose is mostly below 0.2, others above 0.4."""
    return np.sqrt(((examples - pose) ** 2).sum(axis=2).mean(axis=1))


class CommandBook:
    """All commands, kept in one JSON file. Only hand points are saved, never pictures."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.actions = dict(DEFAULT_ACTIONS)
        self.poses: dict[str, np.ndarray] = {}  # name: examples x 21 x 2
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.actions |= saved["actions"]
            self.poses = {n: np.array(p).reshape(-1, 21, 2) for n, p in saved["poses"].items()}

    def action(self, name: str | None) -> dict:
        return self.actions.get(name, NOTHING)

    def portrait(self, name: str) -> np.ndarray:
        """One hand to draw for this command: its most typical example."""
        if name not in self.poses:
            return normalize(example(name))
        examples = self.poses[name]
        return examples[distances(examples.mean(axis=0), examples).argmin()]

    def match(self, points: np.ndarray, skip: str | None = None) -> str | None:
        """The recorded pose most like this hand, if any is close enough."""
        pose = normalize(points)
        best, best_distance = None, LIMIT
        for name, examples in self.poses.items():
            if name != skip:
                distance = np.sort(distances(pose, examples))[:3].mean()
                if distance < best_distance:
                    best, best_distance = name, distance
        return best

    def set_action(self, name: str, action: dict) -> None:
        if name not in GESTURES and name not in self.poses:
            raise ValueError("Unknown command")
        with self._lock:
            self._save(self.actions | {name: action}, self.poses)

    def add(self, name: str, examples: np.ndarray, action: dict) -> None:
        """Create a command, or replace its examples."""
        with self._lock:
            self._save(self.actions | {name: action}, self.poses | {name: examples})

    def delete(self, name: str) -> None:
        if name not in self.poses:
            raise ValueError("Unknown command")
        with self._lock:
            self._save(
                {n: a for n, a in self.actions.items() if n != name},
                {n: p for n, p in self.poses.items() if n != name},
            )

    def _save(self, actions: dict, poses: dict) -> None:
        text = json.dumps(
            {"actions": actions, "poses": {n: p.round(4).tolist() for n, p in poses.items()}}
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".tmp")  # so a crash cannot leave half a file
        partial.write_text(text, encoding="utf-8")
        partial.replace(self.path)
        # New dictionaries, because the camera thread may be reading the old ones.
        self.actions, self.poses = actions, poses


class Recorder:
    """Collect examples of one pose while the user holds it in front of the camera."""

    COUNTDOWN = 3.0  # seconds to get the hand ready
    INTERVAL = 0.1  # seconds between examples, so they are not all the same
    EXAMPLES = 40
    MIN_EXAMPLES = 15
    TIMEOUT = 20.0

    def __init__(self, book: CommandBook, name: str, action: dict, now: float):
        self.book, self.name, self.action = book, name, action
        self.state = "countdown"  # then recording, and done or failed
        self.message = ""
        self._start = now + self.COUNTDOWN
        self._next = self._start
        self._examples: list[np.ndarray] = []

    @property
    def active(self) -> bool:
        return self.state in ("countdown", "recording")

    def seconds_left(self, now: float) -> int:
        """What the countdown shows; 0 once it is over."""
        return max(0, int(self._start - now) + 1) if self.state == "countdown" else 0

    @property
    def percent(self) -> int:
        return round(100 * len(self._examples) / self.EXAMPLES)

    def update(self, points: np.ndarray | None, now: float) -> None:
        if not self.active:
            return
        if now < self._start:
            self.message = f"Get ready: {int(self._start - now) + 1}"
            return
        self.state = "recording"
        if points is None:
            self.message = f"Show your hand ({self.percent}%)"
        elif now >= self._next:
            self._examples.append(normalize(points))
            self._next = now + self.INTERVAL
            self.message = f"Hold it and move a little ({self.percent}%)"
        if len(self._examples) >= self.EXAMPLES or now >= self._start + self.TIMEOUT:
            self._finish()

    def cancel(self) -> None:
        if self.active:
            self.state, self.message = "failed", "Recording cancelled."

    def _finish(self) -> None:
        examples = np.array(self._examples).reshape(-1, 21, 2)
        # Drop odd ones, such as while the hand was still moving into place.
        near = [np.count_nonzero(distances(e, examples) < LIMIT) for e in examples]
        good = examples[np.array(near, dtype=int) >= max(4, len(examples) // 5)]
        if len(good) < self.MIN_EXAMPLES:
            self.state = "failed"
            self.message = (
                "I could not see your hand well enough. Come closer, add light and try again."
                if len(examples) < self.MIN_EXAMPLES
                else "Your hand changed too much. Hold one pose and try again."
            )
            return
        message = f"'{self.name}' is ready." + self._warning(good)
        try:
            self.book.add(self.name, good, self.action)
        except OSError as error:
            self.state, self.message = "failed", f"Could not save it: {error.strerror}"
            return
        self.state, self.message = "done", message

    def _warning(self, examples: np.ndarray) -> str:
        """Say when it can be confused with another command."""
        own = [self.book.match(e, skip=self.name) for e in examples]
        for name in set(own) - {None}:
            if own.count(name) > len(own) / 5:
                return f" It looks a lot like '{name}', so they may get mixed up."
        built_in = [name_gesture(e) for e in examples]
        for name in set(built_in) - {None}:
            if built_in.count(name) > len(built_in) / 2:
                return f" It looks like the built-in '{name}', which it now replaces."
        return ""
