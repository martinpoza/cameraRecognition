"""Download the pre-trained models and check they are the expected files.

Run with: python -m camerarec.models
"""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CUSTOM_DIR = MODELS_DIR / "custom"  # models trained by the user


@dataclass(frozen=True)
class ModelFile:
    filename: str
    url: str
    sha256: str

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.filename


YOLOX_TINY = ModelFile(
    "yolox_tiny.onnx",
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
    "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
)
# Starting point for training new objects; only needed for that.
SSDLITE = ModelFile(
    "ssdlite320_mobilenet_v3_large_coco.pth",
    "https://download.pytorch.org/models/"
    "ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
    "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2",
)
YUNET = ModelFile(
    "face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)


def require(model: ModelFile) -> Path:
    if not model.path.exists():
        raise FileNotFoundError(
            f"Missing {model.filename}. Run: python -m camerarec.models"
        )
    return model.path


def download(model: ModelFile) -> None:
    if model.path.exists():
        data = model.path.read_bytes()
    else:
        print(f"Downloading {model.filename} ...")
        with urllib.request.urlopen(model.url, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != model.sha256:
        raise ValueError(f"{model.filename} does not match its expected checksum")
    if not model.path.exists():
        MODELS_DIR.mkdir(exist_ok=True)
        model.path.write_bytes(data)
    print(f"{model.filename}: OK")


if __name__ == "__main__":
    for model_file in (YOLOX_TINY, YUNET, SSDLITE):
        download(model_file)
