import numpy as np
import pytest

from camerarec import overlay
from camerarec.gestures import example
from camerarec.types import Detection, Track


@pytest.mark.parametrize("corner", [(-50, -50), (100, 80), (310, 230), (900, 900)])
def test_drawing_works_anywhere(corner):
    frame = np.zeros((240, 320, 3), np.uint8)
    points = example("victory") * 30 + corner
    body = np.full((17, 2), np.nan)
    body[5:9] = np.array(corner) + [(0, 0), (40, 0), (0, 40), (40, 40)]
    box = (*corner, corner[0] + 60, corner[1] + 60)
    tracks = [
        Track(1, Detection("hand", 0.9, box, {"gesture": "victory"}, points), 0, 0),
        Track(2, Detection("person", 0.9, box, {}, body), 0, 0),
        Track(3, Detection("person", 0.9, box, {}, np.full((17, 2), np.nan)), 0, 0),
        Track(4, Detection("cup", 0.9, box), 0, 0),
    ]
    overlay.draw_tracks(frame, tracks)
    overlay.draw_hold(frame, tracks[0], 0.5)
    assert frame.any() == (corner != (900, 900))  # that one is outside the picture


def test_boxes_have_the_colour_of_their_label():
    frame = np.zeros((240, 320, 3), np.uint8)
    overlay.draw_tracks(frame, [Track(1, Detection("cup", 0.9, (100, 100, 200, 200)), 0, 0)])
    assert tuple(frame[100, 105]) == overlay.color_for("cup")
