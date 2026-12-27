"""Download the pre-trained models and check they are the expected files.

Run with: python -m camerarec.models
"""

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
CUSTOM_DIR = MODELS_DIR / "custom"  # models trained by the user


@dataclass(frozen=True)
class ModelFile:
    filename: str
    url: str
    sha256: str
    zip_member: str | None = None  # when the download is a ZIP, the file inside it

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.filename


YOLOX_TINY = ModelFile(
    "yolox_tiny.onnx",
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
    "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
)
RTMPOSE = ModelFile(
    "rtmpose_t_body_256x192.onnx",
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip",
    "a6c2f6a3896a4d51131d14d7a80a3d08b50f559af5a58a45d5b098aef510a70f",
    "20230831/rtmpose_onnx/rtmpose-t_simcc-body7_pt-body7_420e-256x192-"
    "026a1439_20230504/end2end.onnx",
)
PALMS = ModelFile(
    "palm_detection_mediapipe_2023feb.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx",
    "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c",
)
HAND_POINTS = ModelFile(
    "handpose_estimation_mediapipe_2023feb.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx",
    "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c",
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
        if model.zip_member:
            data = zipfile.ZipFile(io.BytesIO(data)).read(model.zip_member)
    if hashlib.sha256(data).hexdigest() != model.sha256:
        raise ValueError(f"{model.filename} does not match its expected checksum")
    if not model.path.exists():
        MODELS_DIR.mkdir(exist_ok=True)
        model.path.write_bytes(data)
    print(f"{model.filename}: OK")


if __name__ == "__main__":
    for model_file in (YOLOX_TINY, YUNET, RTMPOSE, PALMS, HAND_POINTS, SSDLITE):
        download(model_file)
