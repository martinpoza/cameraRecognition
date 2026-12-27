import numpy as np
import pytest

from camerarec import desktop
from camerarec.commands import CommandBook, Recorder

RNG = np.random.default_rng(1)
SPIDER, OTHER = RNG.uniform(0, 100, (2, 21, 2))
PLAY = {"kind": "media", "value": "play"}


def seen(pose, size=1.0, noise=1.5):
    """The pose somewhere else in the picture, a little different each time."""
    return (pose + RNG.normal(0, noise, pose.shape)) * size + RNG.uniform(0, 300, 2)


def record(book, name, look, seconds=30):
    recorder = Recorder(book, name, PLAY, now=0)
    for i in range(seconds * 10):
        recorder.update(look(i), i / 10)
    return recorder


def test_recorded_pose_is_recognised_and_survives_a_restart(tmp_path):
    book = CommandBook(tmp_path / "data" / "commands.json")
    recorder = record(book, "spider", lambda i: seen(SPIDER))
    assert recorder.state == "done" and recorder.percent == 100
    book = CommandBook(book.path)
    assert book.action("spider") == PLAY
    assert book.match(seen(SPIDER, size=3)) == "spider"
    assert book.match(seen(OTHER)) is None
    book.delete("spider")
    assert CommandBook(book.path).match(seen(SPIDER)) is None


def test_nothing_is_recorded_during_the_countdown(tmp_path):
    book = CommandBook(tmp_path / "commands.json")
    recorder = record(book, "spider", lambda i: seen(OTHER if i < 30 else SPIDER))
    assert recorder.state == "done"
    assert book.match(seen(OTHER)) is None


@pytest.mark.parametrize(
    "look, reason",
    [
        (lambda i: None, "could not see"),
        (lambda i: RNG.uniform(0, 100, (21, 2)), "changed too much"),
    ],
)
def test_bad_recording_saves_nothing(tmp_path, look, reason):
    book = CommandBook(tmp_path / "commands.json")
    recorder = record(book, "spider", look)
    assert recorder.state == "failed" and reason in recorder.message
    assert not book.poses and not book.path.exists()


def test_two_equal_poses_give_a_warning(tmp_path):
    book = CommandBook(tmp_path / "commands.json")
    record(book, "spider", lambda i: seen(SPIDER))
    assert "looks a lot like 'spider'" in record(book, "copy", lambda i: seen(SPIDER)).message
    # Recording the same one again is not a clash with itself.
    book.delete("copy")
    assert "looks a lot" not in record(book, "spider", lambda i: seen(SPIDER)).message


def test_actions_are_checked(monkeypatch, tmp_path):
    monkeypatch.setattr(desktop, "list_programs", lambda: {"Spotify": tmp_path / "s.lnk"})
    good = [("keys", "Ctrl+Shift+S"), ("open", "https://example.com/a"), ("open", "Spotify"),
            ("volume", "up"), ("none", "")]
    for kind, value in good:
        assert desktop.check_action({"kind": kind, "value": value})["kind"] == kind
    bad = [("keys", "ctrl+"), ("keys", "hello"), ("open", "C:/x.exe"), ("open", "file:///c:/x"),
           ("open", "https://"), ("volume", "loud"), ("run", "x"), (None, None)]
    for kind, value in bad:
        with pytest.raises(ValueError):
            desktop.check_action({"kind": kind, "value": value})
    with pytest.raises(ValueError):
        desktop.check_action("keys")


def test_running_actions(monkeypatch):
    pressed, opened = [], []
    monkeypatch.setattr(desktop, "press", pressed.append)
    monkeypatch.setattr(desktop.webbrowser, "open", opened.append)
    monkeypatch.setattr(desktop, "list_programs", dict)
    assert desktop.run({"kind": "keys", "value": "alt+tab"}) == "Pressed alt+tab"
    assert desktop.run({"kind": "volume", "value": "up"}) == "Volume up"
    assert desktop.run(PLAY) == "Play / pause"
    desktop.run({"kind": "open", "value": "https://example.com"})
    assert pressed == [[0x12, 0x09], [0xAF], [0xB3]] and opened == ["https://example.com"]
    with pytest.raises(OSError):
        desktop.run({"kind": "open", "value": "Gone"})
