import numpy as np
import pytest

from camerarec.detectors import DETECTORS
from camerarec.detectors.objects import COCO_LABELS
from camerarec.models import YOLOX_TINY, YUNET

needs_models = pytest.mark.skipif(
    not (YOLOX_TINY.path.exists() and YUNET.path.exists()),
    reason="run: python -m camerarec.models",
)


def test_there_are_80_labels():
    assert len(COCO_LABELS) == len(set(COCO_LABELS)) == 80


@needs_models
@pytest.mark.parametrize("name", DETECTORS)
@pytest.mark.parametrize("shape", [(480, 640, 3), (1280, 720, 3)])
def test_blank_frame_has_no_detections(name, shape):
    assert DETECTORS[name]().detect(np.zeros(shape, np.uint8)) == []
