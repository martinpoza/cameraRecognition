"""Read frames from a webcam, a phone stream or a video file."""

import sys
import threading
from pathlib import Path

import cv2
import numpy as np


class FrameSource:
    """Live sources skip to the newest frame; files return every frame in order."""

    def __init__(self, source: str):
        self.is_file = Path(source).is_file()
        self.is_live = not self.is_file
        if source.isdigit() and self.is_live:
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            self.capture = cv2.VideoCapture(int(source), backend)
        else:
            self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError(
                f"Could not open '{source}'. Is the camera in use by another app, "
                "or is the path or address wrong?"
            )
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0

        self._frame: np.ndarray | None = None
        self._ended = False
        self._condition = threading.Condition()
        self._thread = None
        if self.is_live:
            self._thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread.start()

    def _read_loop(self) -> None:
        while not self._ended:
            ok, frame = self.capture.read()
            with self._condition:
                if ok:
                    self._frame = frame
                else:
                    self._ended = True
                self._condition.notify()

    def read(self) -> np.ndarray | None:
        """Return the next frame, or None when the source has ended."""
        if not self.is_live:
            ok, frame = self.capture.read()
            return frame if ok else None
        with self._condition:
            self._condition.wait_for(
                lambda: self._frame is not None or self._ended, timeout=10
            )
            frame, self._frame = self._frame, None
            return frame

    def close(self) -> None:
        self._ended = True
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                return  # stuck on an unplugged camera; releasing now could crash
        self.capture.release()
