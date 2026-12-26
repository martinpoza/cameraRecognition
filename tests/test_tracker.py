import pytest

from camerarec.tracker import IouTracker, iou
from camerarec.types import Detection


def det(x, label="cup"):
    return Detection(label, 0.9, (x, 0, x + 100, 100))


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_moving_object_keeps_its_id_and_age():
    tracker = IouTracker()
    assert tracker.update([det(0)], 0.0) == []  # needs two hits to be shown
    ids = {tracker.update([det(i * 20)], float(i))[0].id for i in range(1, 6)}
    assert ids == {1}
    assert tracker.tracks[0].age == 5.0


def test_two_objects_do_not_swap_ids():
    tracker = IouTracker(min_hits=1)
    tracker.update([det(0), det(300)], 0.0)
    tracks = tracker.update([det(310), det(10)], 1.0)
    assert {t.id: t.detection.box[0] for t in tracks} == {1: 10, 2: 310}


def test_different_labels_never_match():
    tracker = IouTracker(min_hits=1)
    tracker.update([det(0, "cup")], 0.0)
    assert [t.id for t in tracker.update([det(0, "bottle")], 1.0)] == [2]


def test_survives_short_gap_but_not_long_one():
    tracker = IouTracker(min_hits=1, max_missed=2)
    tracker.update([det(0)], 0.0)
    assert tracker.update([], 1.0) == []
    assert tracker.update([det(0)], 2.0)[0].id == 1
    for i in range(3):
        tracker.update([], 3.0 + i)
    assert tracker.update([det(0)], 9.0)[0].id == 2
