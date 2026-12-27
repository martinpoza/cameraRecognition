"""How every ONNX model is loaded."""

from pathlib import Path

import onnxruntime as ort


def load_session(model: Path | bytes) -> ort.InferenceSession:
    options = ort.SessionOptions()
    # By default a model that has finished keeps its threads busy for a while, which
    # slows down the next one. With five models this makes each frame twice as fast.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    source = model if isinstance(model, bytes) else str(model)
    return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])
