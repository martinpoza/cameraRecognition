"""Detector registry. Add a new built-in detector here and the apps pick it up."""

from collections.abc import Callable
from functools import cache, partial

import numpy as np

from ..models import CUSTOM_DIR
from ..types import Detection
from .base import Detector
from .custom import CustomDetector
from .faces import FaceDetector
from .hands import HandDetector
from .objects import COCO_LABELS, ObjectDetector
from .pose import PoseDetector


@cache
def shared_objects() -> ObjectDetector:
    """One object detector for "objects" and "pose", so each frame is searched once."""
    return ObjectDetector()


BUILT_IN: dict[str, Callable[[], Detector]] = {
    "objects": shared_objects,
    "faces": FaceDetector,
    "pose": lambda: PoseDetector(shared_objects().detect),
    "hands": HandDetector,
}


def available_detectors() -> dict[str, Callable[[], Detector]]:
    """Built-in detectors plus every model the user has trained."""
    custom = {
        path.stem: partial(CustomDetector, path)
        for path in sorted(CUSTOM_DIR.glob("*.onnx"))
        if path.stem not in BUILT_IN
    }
    return BUILT_IN | custom


def detectors_for(label: str) -> set[str]:
    """Names of the detectors that can find this. Any one of them is enough."""
    if label == "person":
        return {"objects", "pose"}
    return {{"face": "faces", "hand": "hands"}.get(
        label, "objects" if label in COCO_LABELS else label
    )}


def detect_all(detectors: dict[str, Detector], frame: np.ndarray) -> list[Detection]:
    """Run several detectors on a frame."""
    detections = [d for detector in detectors.values() for d in detector.detect(frame)]
    if "pose" in detectors:  # it returns the same people again, with their points
        detections = [
            d for d in detections if d.label != "person" or d.points is not None
        ]
    return detections
