"""Background thread that reads the camera, runs detectors and draws the result."""

import threading
import time

import cv2
import numpy as np

from ..detectors import available_detectors
from ..overlay import draw_tracks
from ..source import FrameSource
from ..tracker import IouTracker


class Engine:
    def __init__(self, source: str):
        self.source = source
        self.error: str | None = None
        self.fps = 0.0
        self.enabled = set(available_detectors())
        self.paused = False  # camera off, so training needs no camera and gets the CPU
        self._changed = threading.Condition()
        self._reconnect = True
        self._stopping = False
        self._frame: np.ndarray | None = None
        self._jpeg = _encode(np.zeros((480, 640, 3), np.uint8))
        self._sequence = 0
        self._loaded = {}
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        with self._changed:
            self._stopping = True
            self._changed.notify_all()
        self._thread.join(timeout=5)

    def connect(self, source: str) -> None:
        with self._changed:
            self.source = source
            self.error = None
            self._reconnect = True
            self._changed.notify_all()

    def pause(self) -> None:
        with self._changed:
            self.paused = True
            self.error = None
            self._changed.notify_all()

    def resume(self) -> None:
        with self._changed:
            self.paused = False
            self._reconnect = True
            self._changed.notify_all()

    def reload(self, name: str) -> None:
        """Use the newly trained version of a detector."""
        self._loaded.pop(name, None)
        self.enabled = self.enabled | {name}

    def latest_frame(self) -> np.ndarray | None:
        """The camera picture without boxes drawn on it."""
        with self._changed:
            return None if self._frame is None else self._frame.copy()

    def stream(self):
        """Yield annotated JPEGs for as long as the browser is connected."""
        seen = -1
        while not self._stopping:
            with self._changed:
                # The timeout resends a picture, which notices closed browsers.
                self._changed.wait_for(lambda: self._sequence != seen, timeout=2)
                seen, jpeg = self._sequence, self._jpeg
            yield jpeg

    def _run(self) -> None:
        camera = None
        tracker = IouTracker()
        previous = time.perf_counter()
        while not self._stopping:
            if self.paused:
                if camera is not None:
                    camera.close()
                    camera = None
                with self._changed:
                    self._frame, self.fps = None, 0.0
                    self._jpeg = _encode(np.zeros((480, 640, 3), np.uint8))
                    self._sequence += 1
                    self._changed.notify_all()
                    self._changed.wait_for(lambda: not self.paused or self._stopping)
                continue
            if self._reconnect:
                self._reconnect = False
                if camera is not None:
                    camera.close()
                camera, tracker = None, IouTracker()
                try:
                    camera = FrameSource(self.source)
                except RuntimeError as error:
                    self._fail(str(error))
            if camera is None:
                with self._changed:
                    self._changed.wait_for(
                        lambda: self._reconnect or self.paused or self._stopping
                    )
                continue

            frame = camera.read()
            if frame is None:
                camera.close()
                camera = None
                if not self._reconnect:
                    self._fail("The camera stopped sending pictures. Check its cable.")
                continue
            view = frame.copy()
            try:
                detections = self._detect(frame)
                draw_tracks(view, tracker.update(detections, time.perf_counter()))
            except Exception as error:  # keep the camera alive and show why
                self.error = f"Recognition failed: {error}"
                self.enabled = set()

            now = time.perf_counter()
            instant = 1 / max(now - previous, 1e-6)
            self.fps = 0.9 * self.fps + 0.1 * instant if self.fps else instant
            previous = now
            jpeg = _encode(view)
            with self._changed:
                self._frame, self._jpeg = frame, jpeg
                self._sequence += 1
                self._changed.notify_all()
        if camera is not None:
            camera.close()

    def _detect(self, frame: np.ndarray) -> list:
        available = available_detectors()
        detections = []
        for name in sorted(self.enabled & available.keys()):
            if name not in self._loaded:
                self._loaded[name] = available[name]()
            detections += self._loaded[name].detect(frame)
        return detections

    def _fail(self, message: str) -> None:
        with self._changed:
            self.error = message
            self.fps = 0.0
            self._frame = None


def _encode(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
