"""Detector registry. Add a new detector here and the CLI picks it up."""

from collections.abc import Callable

from .base import Detector
from .faces import FaceDetector
from .objects import ObjectDetector

DETECTORS: dict[str, Callable[[], Detector]] = {
    "objects": ObjectDetector,
    "faces": FaceDetector,
}
