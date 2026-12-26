import numpy as np
import pytest

from camerarec import collect


class FakeSource:
    def __init__(self, _):
        self.closed = False

    def read(self):
        return np.zeros((100, 200, 3), np.uint8)

    def close(self):
        self.closed = True


def play(monkeypatch, tmp_path, keys, box=(20, 10, 40, 20)):
    """Run the tool with scripted key presses and a scripted box."""
    pressed = iter(keys)
    monkeypatch.setattr(collect, "DATA_DIR", tmp_path)
    monkeypatch.setattr(collect, "FrameSource", FakeSource)
    monkeypatch.setattr(collect.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(collect.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(collect.cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(collect.cv2, "waitKey", lambda _: ord(next(pressed)))
    monkeypatch.setattr(collect.cv2, "selectROI", lambda *_, **__: box)
    collect.run("pen", "0")
    return collect.Dataset(tmp_path / "pen")


def test_photo_is_saved_with_normalised_box(monkeypatch, tmp_path):
    dataset = play(monkeypatch, tmp_path, " q")
    (label,) = dataset.labels.glob("*.txt")
    assert [float(v) for v in label.read_text().split()] == [0, 0.2, 0.2, 0.2, 0.2]
    (image,) = dataset.images.glob("*.jpg")
    assert image.stem == label.stem
    # The help text drawn on the preview must not end up in the training photo.
    assert collect.cv2.imread(str(image)).max() == 0


def test_photo_without_object_and_undo(monkeypatch, tmp_path):
    assert play(monkeypatch, tmp_path, " nnuq").counts() == (1, 1)
    # A new session keeps old photos: undo has nothing to remove.
    assert play(monkeypatch, tmp_path, "uq").counts() == (1, 1)


def test_cancelled_box_saves_nothing(monkeypatch, tmp_path):
    assert play(monkeypatch, tmp_path, " q", box=(0, 0, 0, 0)).counts() == (0, 0)


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "a b"])
def test_unsafe_names_are_rejected(bad):
    with pytest.raises(collect.argparse.ArgumentTypeError):
        collect.object_name(bad)
