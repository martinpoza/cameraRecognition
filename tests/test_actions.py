import numpy as np
import pytest

from camerarec.actions import ActionReader
from camerarec.types import Detection, Track


def body(**moved):
    """Someone standing, 17 points. Keyword arguments move some of them."""
    points = np.array([
        (100, 40), (95, 35), (105, 35), (90, 38), (110, 38),   # head
        (80, 70), (120, 70), (75, 105), (125, 105), (75, 140), (125, 140),  # arms
        (88, 140), (112, 140), (88, 190), (112, 190), (88, 240), (112, 240),  # legs
    ], float)
    names = {"left_elbow": 7, "right_elbow": 8, "left_wrist": 9, "right_wrist": 10}
    for name, place in moved.items():
        points[names[name]] = place
    return points


def watch(frames, fps=10):
    reader = ActionReader()
    for i, points in enumerate(frames):
        track = Track(1, Detection("person", 1, (0, 0, 1, 1), points=points), 0, i / fps)
        reader.update([track], i / fps)
    return track.detection.info.get("action")


def up(x):
    return body(left_elbow=(65, 80), left_wrist=(x, 45))


def test_still_postures():
    assert watch([body()] * 10) == "standing"
    sitting = body()
    sitting[13:15, 1] = 150
    sitting[15:17, 1] = 200
    assert watch([sitting] * 10) == "sitting"
    assert watch([up(65)] * 10) == "hand raised"
    both = up(65)
    both[8], both[10] = (135, 80), (135, 45)
    assert watch([both] * 10) == "hands up"


def test_waving_needs_real_movement():
    swing = [up(65 + 25 * np.sin(i * 1.2)) for i in range(15)]
    tremble = [up(65 + 2 * np.sin(i * 1.2)) for i in range(15)]
    assert watch(swing) == "waving"
    assert watch(tremble) == "hand raised"


def test_walking_sideways():
    assert watch([body() + (i * 8, 0) for i in range(15)]) == "walking"


def test_hidden_points():
    waist_up = body()
    waist_up[11:] = np.nan
    assert watch([waist_up] * 5) is None
    assert watch([np.full((17, 2), np.nan)] * 5) is None


@pytest.mark.filterwarnings("error")
def test_no_numeric_warnings():
    watch([np.full((17, 2), np.nan), body(), up(65)])
