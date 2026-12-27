import numpy as np
import pytest

from camerarec import desktop
from camerarec.commands import CommandBook, MovementRecorder
from camerarec.gestures import example
from camerarec.movements import MovementReader
from camerarec.types import Detection, Track
from camerarec.web import engine as engine_module
from camerarec.web.engine import Engine

RNG = np.random.default_rng(4)
OPEN, FIST = example("open hand"), example("fist")
NEXT = {"kind": "media", "value": "next"}
PATHS = {
    "left": lambda u: (-3 * u, 0),
    "right": lambda u: (3 * u, 0),
    "circle": lambda u: (1.4 * np.sin(6.28 * u), 1.4 - 1.4 * np.cos(6.28 * u)),
}


def hands(kind, fps=12, seconds=0.7, size=60.0):
    """Points and times of a hand that is still, makes the movement and is still again."""
    for t in np.arange(0, seconds + 1.4, 1 / fps):
        u = np.clip((t - 0.6) / seconds, 0, 1)
        shape = OPEN * (1 - u) + FIST * u if kind == "close" else OPEN
        place = PATHS.get(kind, lambda u: (0, 0))(u)
        yield (shape + RNG.normal(0, 0.012, shape.shape) + place) * size + 300, t


def read(kind, **how):
    reader = MovementReader()
    return [m for points, t in hands(kind, **how) if (m := reader.update(points, t)) is not None]


@pytest.fixture
def book(tmp_path):
    book = CommandBook(tmp_path / "commands.json")
    for kind in ("left", "right", "circle", "close"):
        book.add(kind, np.array([read(kind)[0] for _ in range(4)]), NEXT, movement=True)
    return book


@pytest.mark.parametrize("kind", ["left", "right", "circle", "close"])
@pytest.mark.parametrize("how", [{}, {"fps": 25, "size": 120}, {"fps": 7, "seconds": 1.1}])
def test_movements_are_told_apart_at_any_speed_and_distance(book, kind, how):
    movement, = read(kind, **how)
    assert book.match_movement(movement) == kind
    assert CommandBook(book.path).match_movement(movement) == kind  # after a restart


def test_a_still_hand_is_not_a_movement():
    assert read("still") == []


def test_unknown_movement_matches_nothing(book):
    book.delete("circle")
    assert book.match_movement(read("circle")[0]) is None


def test_long_wandering_is_not_a_movement():
    reader = MovementReader()
    found = [reader.update(OPEN * 60 + (300 + 200 * np.sin(2 * t), 300), t)
             for t in np.arange(0, 6, 0.1)]
    assert not any(m is not None for m in found)


def record(tmp_path, kinds):
    book = CommandBook(tmp_path / "commands.json")
    recorder, start = MovementRecorder(book, "swipe", NEXT, now=-3), 0.0
    for kind in kinds:
        for step in (kind, "back"):  # the way back is not a repetition
            for points, t in hands("left" if step == "back" else kind):
                recorder.update(points, start + t)
            start += 2.1
    recorder.update(None, start + 60)
    return book, recorder


def test_recording_a_movement(tmp_path):
    book, recorder = record(tmp_path, ["right"] * 5)
    assert recorder.state == "done", recorder.message
    assert book.match_movement(read("right")[0]) == "swipe"
    assert book.match_movement(read("left")[0]) is None
    assert len(book.describe("swipe")["path"]) == 16


@pytest.mark.parametrize("kinds, reason", [
    (["still"], "enough movements"),
    (["right", "circle", "close", "right", "circle"], "too different"),
])
def test_bad_recording_saves_nothing(tmp_path, kinds, reason):
    book = CommandBook(tmp_path / "commands.json")
    recorder, start = MovementRecorder(book, "swipe", NEXT, now=-3), 0.0
    for kind in kinds:
        for points, t in hands(kind):
            recorder.update(points, start + t)
        start += 4
    recorder.update(None, start + 60)
    assert recorder.state == "failed" and reason in recorder.message
    assert not book.movements and not book.path.exists()


def test_pose_and_movement_cannot_share_a_name(book):
    book.add("left", np.zeros((1, 21, 2)), NEXT)
    assert "left" in book.poses and "left" not in book.movements


def test_movement_runs_once_and_its_last_pose_does_not(book, monkeypatch):
    done = []
    monkeypatch.setattr(desktop, "run", lambda action: done.append(action["value"]) or "ok")
    book.set_action("open hand", {"kind": "media", "value": "play"})
    engine = Engine("0")
    engine.commands = book

    def show(points, now):
        info = {} if points is None else {"gesture": "open hand"}
        box = (0, 0, 9, 9)
        engine._follow_hand(
            [] if points is None else [Track(1, Detection("hand", 0.9, box, info, points), 0, 0)],
            now,
        )

    for points, t in hands("right"):
        show(points, t + 100)
        last = points
    for t in np.arange(102.1, 105, 0.08):  # the open hand stays there
        show(last, t)
    assert done == ["next"]
    for t in np.arange(105, 106, 0.08):
        show(None, t)
    for t in np.arange(106, 107.5, 0.08):  # shown again, now it is a pose
        show(last, t)
    assert done == ["next", "play"]


def test_other_detectors_rest_while_a_hand_is_seen(book, monkeypatch):
    calls = []

    class Fake:
        def __init__(self, name, label):
            self.name, self.label = name, label

        def detect(self, frame):
            calls.append(self.name)
            return [Detection(self.label, 0.9, (0, 0, 9, 9), {}, OPEN)]

    fakes = {"hands": Fake("hands", "hand"), "objects": Fake("objects", "cup")}
    monkeypatch.setattr(engine_module, "available_detectors", lambda: dict.fromkeys(fakes))
    engine = Engine("0")
    engine.commands, engine.enabled, engine._loaded = book, set(fakes), fakes
    for _ in range(8):
        found = engine._detect(np.zeros((9, 9, 3), np.uint8))
        assert sorted(d.label for d in found) == ["cup", "hand"]
    assert calls.count("hands") == 8 and calls.count("objects") == 2
    engine.enabled = {"hands"}  # turned off: its last results must go away
    assert [d.label for d in engine._detect(np.zeros((9, 9, 3), np.uint8))] == ["hand"]
