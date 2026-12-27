"""Commands: hand poses and movements, and what each one does.

Some poses are built in; the user records the rest.
"""

import json
import re
import threading
from pathlib import Path

import numpy as np

from .gestures import GESTURES, distances, example, name_gesture, normalize
from .movements import MovementReader, difference, tolerance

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


class CommandBook:
    """All commands, kept in one JSON file. Only hand points are saved, never pictures."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.actions = dict(DEFAULT_ACTIONS)
        self.poses: dict[str, np.ndarray] = {}  # name: examples x 21 x 2
        self.movements: dict[str, np.ndarray] = {}  # name: examples x STEPS x 22 x 2
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.actions |= saved["actions"]
            self.poses = {n: np.array(p).reshape(-1, 21, 2) for n, p in saved["poses"].items()}
            self.movements = {n: np.array(m) for n, m in saved.get("movements", {}).items()}
        self._tolerances = {n: tolerance(m) for n, m in self.movements.items()}

    @property
    def recorded(self) -> list[str]:
        """Names of the commands made by the user."""
        return sorted([*self.poses, *self.movements])

    def action(self, name: str | None) -> dict:
        return self.actions.get(name, NOTHING)

    def describe(self, name: str) -> dict:
        """What the page needs to list and draw a command, by its most typical example."""
        drawing = {"name": name, "action": self.action(name), "built_in": False}
        if name in self.movements:
            examples = self.movements[name]
            typical = examples[
                np.argmin([sum(difference(a, b) for b in examples) for a in examples])
            ]
            return drawing | {
                "path": typical[:, 0].round(3).tolist(),
                "first": typical[0, 1:].round(3).tolist(),
                "points": typical[-1, 1:].round(3).tolist(),
            }
        if name in self.poses:
            examples = self.poses[name]
            points = examples[distances(examples.mean(axis=0), examples).argmin()]
        else:
            points = normalize(example(name))
            drawing["built_in"] = True
        return drawing | {"points": points.round(3).tolist()}

    def describe_all(self) -> list[dict]:
        names = [*self.recorded, *(g for g in GESTURES if g not in self.recorded)]
        return [self.describe(name) for name in names]

    def match_movement(self, movement: np.ndarray, skip: str | None = None) -> str | None:
        """The recorded movement most like this one, if any is close enough."""
        best, best_score = None, 1.0
        tolerances = self._tolerances
        for name, examples in self.movements.items():
            if name != skip and name in tolerances:
                score = min(difference(movement, e) for e in examples) / tolerances[name]
                if score < best_score:
                    best, best_score = name, score
        return best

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
        if name not in GESTURES and name not in self.recorded:
            raise ValueError("Unknown command")
        with self._lock:
            self._save(self.actions | {name: action}, self.poses, self.movements)

    def add(self, name: str, examples: np.ndarray, action: dict, movement=False) -> None:
        """Create a command, or replace its examples."""
        with self._lock:
            poses, movements = _without(self.poses, name), _without(self.movements, name)
            (movements if movement else poses)[name] = examples
            self._save(self.actions | {name: action}, poses, movements)

    def delete(self, name: str) -> None:
        if name not in self.recorded:
            raise ValueError("Unknown command")
        with self._lock:
            self._save(
                _without(self.actions, name),
                _without(self.poses, name),
                _without(self.movements, name),
            )

    def _save(self, actions: dict, poses: dict, movements: dict) -> None:
        text = json.dumps(
            {
                "actions": actions,
                "poses": {n: p.round(4).tolist() for n, p in poses.items()},
                "movements": {n: m.round(4).tolist() for n, m in movements.items()},
            }
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".tmp")  # so a crash cannot leave half a file
        partial.write_text(text, encoding="utf-8")
        partial.replace(self.path)
        # New dictionaries, because the camera thread may be reading the old ones.
        self._tolerances = {n: tolerance(m) for n, m in movements.items()}
        self.actions, self.poses, self.movements = actions, poses, movements


def _without(items: dict, name: str) -> dict:
    return {n: value for n, value in items.items() if n != name}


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


class MovementRecorder:
    """Learn a movement from a few repetitions, one at a time."""

    COUNTDOWN = 3.0
    REPEATS = 5
    MIN_EXAMPLES = 3
    REST = 1.6  # seconds to bring the hand back, which must not count as a repetition
    TIMEOUT = 60.0
    ALIKE = 0.6  # repetitions further apart than this are not the same movement

    def __init__(self, book: CommandBook, name: str, action: dict, now: float):
        self.book, self.name, self.action = book, name, action
        self.state = "countdown"  # then recording, and done or failed
        self.message = ""
        self.reader = MovementReader()
        self._start = now + self.COUNTDOWN
        self._ready = self._start  # when the next repetition may begin
        self._examples: list[np.ndarray] = []

    @property
    def active(self) -> bool:
        return self.state in ("countdown", "recording")

    @property
    def percent(self) -> int:
        return round(100 * len(self._examples) / self.REPEATS)

    def seconds_left(self, now: float) -> int:
        return max(0, int(self._start - now) + 1) if self.state == "countdown" else 0

    def update(self, points: np.ndarray | None, now: float) -> None:
        if not self.active:
            return
        if now < self._start:
            self.message = "Get ready, hand still"
            return
        self.state = "recording"
        if now >= self._start + self.TIMEOUT:
            return self._finish()
        movement = self.reader.update(points, now)
        if now < self._ready:
            self.message = "Good. Bring your hand back"
            if self.reader.active:  # still on its way
                self._ready = max(self._ready, now + 0.4)
            return
        if movement is not None:
            self._examples.append(movement)
            self._ready = now + self.REST
            if len(self._examples) >= self.REPEATS:
                self._finish()
        elif points is None and not self.reader.active:
            self.message = "Show your hand"
        else:
            self.message = f"Do it now: {len(self._examples) + 1} of {self.REPEATS}"

    def cancel(self) -> None:
        if self.active:
            self.state, self.message = "failed", "Recording cancelled."

    def _finish(self) -> None:
        # Drop repetitions unlike most of the others.
        good = [
            a for a in self._examples
            if sum(difference(a, b) < self.ALIKE for b in self._examples)
            > len(self._examples) / 2
        ]
        if len(good) < self.MIN_EXAMPLES:
            self.state = "failed"
            self.message = (
                "I did not see enough movements. Start and end with your hand still."
                if len(self._examples) < self.MIN_EXAMPLES
                else "The repetitions were too different. Try again, always the same way."
            )
            return
        clashes = [self.book.match_movement(m, skip=self.name) for m in good]
        try:
            self.book.add(self.name, np.array(good), self.action, movement=True)
        except OSError as error:
            self.state, self.message = "failed", f"Could not save it: {error.strerror}"
            return
        self.message = f"'{self.name}' is ready."
        if other := next((c for c in clashes if c), None):
            self.message += f" It looks a lot like '{other}', so they may get mixed up."
        self.state = "done"
