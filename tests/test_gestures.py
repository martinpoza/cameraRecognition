import numpy as np
import pytest

from camerarec.gestures import GESTURES, GestureControl, example, main_hand, name_gesture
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
    for i in range(round(seconds * 10) + 1):
        control.update(gesture, start + i / 10)


def make_control():
    log = []

    def perform(gesture):
        log.append(gesture)
        return gesture == "thumbs up"  # the only one that repeats

    return GestureControl(perform), log


def test_gesture_needs_holding_and_runs_once_or_repeats():
    control, log = make_control()
    show(control, "victory", 0, 0.5)
    assert log == []  # too short
    show(control, None, 1, 0.5)
    show(control, "victory", 2, 4)
    assert log == ["victory"]
    show(control, "thumbs up", 7, 1.5)
    assert 2 <= log.count("thumbs up") <= 4
    show(control, None, 9, 3)
    assert None not in log


def test_one_misread_frame_does_not_restart_the_hold():
    control, log = make_control()
    for i in range(12):  # 1.1 seconds, misread every fourth frame
        control.update(None if i % 4 == 3 else "victory", i / 10)
    assert log == ["victory"]


def test_new_pose_must_be_shown_again_before_it_runs():
    control, log = make_control()
    control.wait_for_release("spider", 0)
    show(control, "spider", 0.1, 3)
    assert log == []
    show(control, None, 3.2, 0.5)
    show(control, "spider", 4, 1)
    assert log == ["spider"]


def test_only_the_biggest_hand_is_obeyed():
    small, big = (Track(n, Detection("hand", 1, (0, 0, 9, n)), 0, 0) for n in (5, 50))
    face = Track(9, Detection("face", 1, (0, 0, 99, 99)), 0, 0)
    assert main_hand([small, big, face]) is big
    assert main_hand([face]) is None


@pytest.mark.parametrize("gesture", GESTURES)
def test_drawings_of_gestures_are_read_as_that_gesture(gesture):
    assert name_gesture(example(gesture)) == gesture


def test_hold_progress():
    control, log = make_control()
    assert control.progress(0) == 0
    control.update("victory", 10)
    assert control.progress(10.4) == pytest.approx(0.5)
    show(control, "victory", 10.1, 1)
    assert log == ["victory"] and control.progress(11.2) == 0  # already done
