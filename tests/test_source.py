import time

import numpy as np
import pytest

from camerarec import source


class FakeCamera:
    """Produces 20 numbered frames, 5 ms apart, then disconnects."""

    def __init__(self, *_):
        self.count = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, _):
        return 30.0

    def read(self):
        time.sleep(0.005)
        self.count += 1
        if self.count > 20:
            return False, None
        return True, np.full((2, 2, 3), self.count, np.uint8)

    def release(self):
        self.released = True


def test_live_source_skips_to_newest_frame_and_ends(monkeypatch):
    monkeypatch.setattr(source.cv2, "VideoCapture", FakeCamera)
    camera = source.FrameSource("0")
    seen = []
    while (frame := camera.read()) is not None:
        seen.append(int(frame[0, 0, 0]))
        time.sleep(0.03)  # slower than the camera
    camera.close()
    assert seen == sorted(set(seen))
    assert seen[-1] == 20
    assert len(seen) < 20
    assert camera.capture.released


def test_missing_file_gives_clear_error():
    with pytest.raises(RuntimeError, match="Could not open"):
        source.FrameSource("does-not-exist.mp4")
