"""Background thread that reads the camera, runs detectors and draws the result."""

import threading
import time
from datetime import datetime

import cv2
import numpy as np

from .. import dataset, desktop
from ..actions import ActionReader
from ..commands import CommandBook, Recorder
from ..detectors import available_detectors, detect_all
from ..gestures import GestureControl, main_hand
from ..models import PROJECT_DIR
from ..overlay import draw_status, draw_tracks
from ..source import FrameSource
from ..tracker import IouTracker

CAPTURES_DIR = PROJECT_DIR / "captures"


class Engine:
    def __init__(self, source: str):
        self.source = source
        self.error: str | None = None
        self.fps = 0.0
        self.enabled = set(available_detectors())
        self.paused = False  # camera off, so training needs no camera and gets the CPU
        self.gesture_control = True  # let hand gestures act on the computer
        self.gesture_message = ""
        self._message_until = 0.0  # when to stop showing it on the video
        self._gestures = GestureControl(self._perform)
        self.commands = CommandBook(dataset.DATA_DIR / "commands.json")
        self.recorder: Recorder | None = None
        self._changed = threading.Condition()
        self._reconnect = True
        self._stopping = False
        self._frame: np.ndarray | None = None
        self._jpeg = _encode(np.zeros((480, 640, 3), np.uint8))
        self._sequence = 0
        self._raw: np.ndarray | None = None  # the frame being looked at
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
        self._stop_recording()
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

    def record(self, name: str, action: dict) -> None:
        """Learn a hand pose from the camera."""
        if self._frame is None:
            raise ValueError("There is no camera picture to use")
        if self.recorder and self.recorder.active:
            raise ValueError("A pose is already being recorded")
        self.enabled = self.enabled | {"hands"}
        self.recorder = Recorder(self.commands, name, action, time.perf_counter())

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
        tracker, actions = IouTracker(), ActionReader()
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
                camera, tracker, actions = None, IouTracker(), ActionReader()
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
                now = time.perf_counter()
                self._raw = frame
                tracks = tracker.update(self._detect(frame), now)
                actions.update(tracks, now)
                self._name_poses(tracks)
                draw_tracks(view, tracks)
                self._follow_hand(tracks, now)
                if self.recorder and self.recorder.active:
                    draw_status(view, self.recorder.message)
                elif now < self._message_until:
                    draw_status(view, self.gesture_message)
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
        names = sorted(self.enabled & available.keys())
        for name in names:
            if name not in self._loaded:
                self._loaded[name] = available[name]()
        return detect_all({name: self._loaded[name] for name in names}, frame)

    def _name_poses(self, tracks: list) -> None:
        """Poses recorded by the user go before the built-in gestures."""
        for track in tracks:
            if track.detection.label == "hand":
                if name := self.commands.match(track.detection.points):
                    track.detection.info["gesture"] = name

    def _follow_hand(self, tracks: list, now: float) -> None:
        """Record the hand, or do what its gesture asks for."""
        hand = main_hand(tracks)
        recorder = self.recorder
        if recorder and recorder.active:
            recorder.update(hand.detection.points if hand else None, now)
            if not recorder.active:
                self._tell(recorder.message)
                # The hand is still up: do not run the new command yet.
                self._gestures.wait_for_release(recorder.name, now)
        elif self.gesture_control:
            self._gestures.update(hand.detection.info.get("gesture") if hand else None, now)

    def _perform(self, gesture: str) -> bool:
        action = self.commands.action(gesture)
        if action["kind"] == "photo":
            self._save_photo()
        elif action["kind"] != "none":
            try:
                self._tell(desktop.run(action))
            except OSError as error:
                self._tell(f"That did not work: {error}")
        return action["kind"] == "volume" and action["value"] != "mute"

    def _tell(self, message: str) -> None:
        self.gesture_message = message
        self._message_until = time.perf_counter() + 2

    def _save_photo(self) -> None:
        """Save the camera picture, without boxes, when a gesture asks for it."""
        name = f"{datetime.now():%Y%m%d-%H%M%S-%f}.jpg"
        try:
            CAPTURES_DIR.mkdir(exist_ok=True)
            (CAPTURES_DIR / name).write_bytes(_encode(self._raw))
            self._tell(f"Saved {name}")
        except OSError as error:  # a full disk must not stop the video
            self._tell(f"Could not save the photo: {error.strerror}")

    def _stop_recording(self) -> None:
        if self.recorder:
            self.recorder.cancel()

    def _fail(self, message: str) -> None:
        self._stop_recording()
        with self._changed:
            self.error = message
            self.fps = 0.0
            self._frame = None


def _encode(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
