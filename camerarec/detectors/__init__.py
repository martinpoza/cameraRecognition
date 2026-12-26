"""Detector registry. Add a new built-in detector here and the apps pick it up."""

from collections.abc import Callable
from functools import partial

from ..models import CUSTOM_DIR
from .base import Detector
from .custom import CustomDetector
from .faces import FaceDetector
from .objects import ObjectDetector

BUILT_IN: dict[str, Callable[[], Detector]] = {
    "objects": ObjectDetector,
    "faces": FaceDetector,
}


def available_detectors() -> dict[str, Callable[[], Detector]]:
    """Built-in detectors plus every model the user has trained."""
    custom = {
        path.stem: partial(CustomDetector, path)
        for path in sorted(CUSTOM_DIR.glob("*.onnx"))
        if path.stem not in BUILT_IN
    }
    return BUILT_IN | custom
