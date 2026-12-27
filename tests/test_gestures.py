import numpy as np
import pytest

from camerarec.gestures import GestureControl, name_gesture
from camerarec.types import Detection, Track

NAN = float("nan")


def hand(fingers="", thumb="in", turn=0.0):
    """An upright hand. `fingers` lists the straight ones: i, m, r and l."""
    points = np.zeros((21, 2))
    for n, letter in enumerate("imrl"):
        x, first = (n - 1) * 20, 5 + 4 * n
        ends = (-100, -130, -150, -170) if letter in fingers else (-100, -125, -105, -85)
        points[first : first + 4] = [(x, y) for y in ends]
    points[1:5] = {
        "in": [(-15, -30), (-25, -55), (-10, -75), (10, -80)],
        "up": [(-20, -40), (-35, -90), (-35, -140), (-35, -180)],
        "touching index": [(-20, -40), (-40, -80), (-35, -115), (-25, -150)],
    }[thumb]
    if thumb == "touching index":
        points[5:9] = [(-20, -100), (-35, -130), (-32, -150), (-25, -152)]
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    return points @ np.array([[c, s], [-s, c]]) + 300


@pytest.mark.parametrize(
    "points, name",
    [
        (hand("imrl"), "open hand"),
        (hand(""), "fist"),
        (hand("i"), "pointing"),
        (hand("im"), "victory"),
        (hand("il"), "rock"),
        (hand("mrl", "touching index"), "ok"),
        (hand("", "up"), "thumbs up"),
        (hand("", "up", turn=180), "thumbs down"),
        (hand("im", turn=70), "victory"),
        (hand("mrl"), None),
        (np.zeros((21, 2)), None),
    ],
)
def test_gesture_names(points, name):
    assert name_gesture(points) == name


def show(control, gesture, start, seconds):
    info = {"gesture": gesture} if gesture else {}
    for i in range(round(seconds * 10) + 1):
        now = start + i / 10
        track = Track(1, Detection("hand", 1, (0, 0, 9, 9), dict(info)), 0, now)
        control.update([track] if gesture else [], now)


def test_gesture_control_needs_holding_and_takes_one_photo():
    log = []
    control = GestureControl(lambda: log.append("photo"), lambda up: log.append(up))
    show(control, "victory", 0, 0.5)
    assert log == []  # too short
    show(control, None, 1, 0.2)
    show(control, "victory", 2, 4)
    assert log == ["photo"]
    show(control, "thumbs down", 7, 1.5)
    assert log[1:] and set(log[1:]) == {False} and len(log[1:]) <= 4
    show(control, "open hand", 10, 3)
    assert True not in log


def test_one_misread_frame_does_not_restart_the_hold():
    log = []
    control = GestureControl(lambda: log.append("photo"), log.append)
    for i in range(12):  # 1.1 seconds, misread every fourth frame
        show(control, None if i % 4 == 3 else "victory", i / 10, 0)
    assert log == ["photo"]
