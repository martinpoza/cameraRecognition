import random

import numpy as np
import pytest

from camerarec import dataset


@pytest.fixture
def pens(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset, "DATA_DIR", tmp_path)
    return dataset.Dataset("pen")


def test_photo_round_trip(pens):
    box = (0.1, 0.2, 0.5, 0.6)
    photo = pens.add(np.zeros((100, 200, 3), np.uint8), [box])
    pens.add(np.zeros((100, 200, 3), np.uint8), [])
    assert pens.counts() == (1, 1)
    assert pens.boxes(photo)[0] == pytest.approx(box, abs=1e-5)
    assert pens.read(photo).shape == (100, 200, 3)
    pens.delete(photo)
    assert pens.counts() == (0, 1)


def test_photos_saved_at_the_same_instant_are_all_kept(pens, monkeypatch):
    class Clock(dataset.datetime):
        @classmethod
        def now(cls):
            return cls(2026, 12, 28)

    monkeypatch.setattr(dataset, "datetime", Clock)
    assert len({pens.add(np.zeros((9, 9, 3), np.uint8), []) for _ in range(3)}) == 3
    assert pens.counts() == (0, 3)


@pytest.mark.parametrize("name", ["../x", "a/b", "", "a b", ".."])
def test_unsafe_names_are_rejected(name):
    with pytest.raises(ValueError):
        dataset.Dataset(name)


def test_box_outside_photo_is_rejected(pens):
    with pytest.raises(ValueError):
        pens.add(np.zeros((10, 10, 3), np.uint8), [(0.5, 0.5, 1.2, 0.9)])
    assert pens.counts() == (0, 0)


def test_split_holds_out_runs_without_overlap():
    train = pytest.importorskip("camerarec.train")
    photos = [f"{i:03}" for i in range(100)]
    kept, held_out = train.split(photos)
    assert len(held_out) == 20
    assert sorted(kept + held_out) == photos


def test_augmented_box_follows_the_object():
    train = pytest.importorskip("camerarec.train")
    image = np.zeros((200, 300, 3), np.uint8)
    image[80:120, 100:190] = 200
    boxes = np.array([[100 / 300, 80 / 200, 190 / 300, 120 / 200]], np.float32)
    rng = random.Random(3)
    checked = 0
    for _ in range(50):
        changed, moved = train.augment(image, boxes, rng)
        # Border padding is mid grey, so look only for the bright object.
        ys, xs = np.nonzero(changed.max(axis=2) > 0.9 * changed.max())
        if len(moved) == 0 or changed.max() < 130 or len(np.unique(changed)) < 2:
            continue
        actual = (xs.min() / 300, ys.min() / 200, xs.max() / 300, ys.max() / 200)
        if np.any(np.array([xs.min(), ys.min()]) == 0):
            continue
        assert moved[0] == pytest.approx(actual, abs=0.02)
        checked += 1
    assert checked > 10
