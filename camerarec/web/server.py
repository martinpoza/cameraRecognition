"""HTTP routes. Everything stays on this computer."""

import importlib.util
import json
import uuid
from urllib.parse import urlsplit

import cv2
from flask import Flask, Response, abort, jsonify, request, send_file

from ..dataset import Dataset, check_name, list_objects
from ..detectors import BUILT_IN, available_detectors
from ..models import CUSTOM_DIR
from .engine import Engine
from .training import TrainingJob

MIN_PHOTOS = 20  # same as camerarec.train, which is slow to import


def create_app(engine: Engine, job: TrainingJob) -> Flask:
    app = Flask(__name__)
    snapshot: dict = {}  # the frozen picture being labelled

    @app.before_request
    def only_this_page():
        """Stop other websites from reaching the camera through the browser."""
        if urlsplit(f"//{request.host}").hostname not in ("127.0.0.1", "localhost"):
            abort(403)
        if request.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none"):
            abort(403)

    @app.errorhandler(ValueError)
    def bad_request(error):
        return jsonify(error=str(error)), 400

    def body() -> dict:
        data = request.get_json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/stream")
    def stream():
        parts = (
            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            for jpeg in engine.stream()
        )
        return Response(parts, mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/status")
    def status():
        objects = []
        for name in list_objects():
            with_object, without = Dataset(name).counts()
            results = CUSTOM_DIR / f"{name}.json"
            objects.append(
                {
                    "name": name, "with": with_object, "without": without,
                    "model": json.loads(results.read_text()) if results.exists() else None,
                }
            )
        return jsonify(
            camera={"source": engine.source, "error": engine.error,
                    "fps": round(engine.fps, 1)},
            detectors=[
                {"name": name, "on": name in engine.enabled}
                for name in available_detectors()
            ],
            objects=objects, training=job.status, training_active=job.active,
            min_photos=MIN_PHOTOS,
        )

    @app.post("/api/camera")
    def camera():
        source = str(body().get("source", "")).strip()
        if not source.isdigit() and not source.startswith(("http://", "https://", "rtsp://")):
            raise ValueError("Use a camera number, such as 1, or a stream address")
        engine.connect(source)
        return jsonify(ok=True)

    @app.post("/api/detectors")
    def detectors():
        data = body()
        name = data.get("name")
        if name not in available_detectors():
            raise ValueError("Unknown detector")
        engine.enabled = engine.enabled | {name} if data.get("on") else engine.enabled - {name}
        return jsonify(ok=True)

    @app.post("/api/snapshot")
    def take_snapshot():
        frame = engine.latest_frame()
        if frame is None:
            raise ValueError("There is no camera picture to use")
        snapshot.clear()
        snapshot[uuid.uuid4().hex] = frame
        return jsonify(id=next(iter(snapshot)))

    @app.get("/api/snapshot/<key>.jpg")
    def get_snapshot(key):
        if key not in snapshot:
            abort(404)
        return Response(cv2.imencode(".jpg", snapshot[key])[1].tobytes(), mimetype="image/jpeg")

    @app.post("/api/photos")
    def add_photo():
        data = body()
        name = check_name(str(data.get("object", "")))
        if name in BUILT_IN:
            raise ValueError(f"'{name}' is the name of a built-in detector")
        frame = snapshot.get(data.get("snapshot"))
        if frame is None:
            raise ValueError("That picture is no longer available. Take another one")
        try:
            boxes = [tuple(float(v) for v in box) for box in data["boxes"]]
            if any(len(box) != 4 for box in boxes):
                raise TypeError
        except (KeyError, TypeError):
            raise ValueError("Boxes are missing or malformed") from None
        photo = Dataset(name).add(frame, boxes)
        snapshot.clear()
        return jsonify(photo=photo)

    @app.get("/api/photos/<name>")
    def photos(name):
        dataset = Dataset(name)
        newest_first = reversed(dataset.photos())
        return jsonify([{"name": p, "boxes": dataset.boxes(p)} for p in newest_first])

    @app.get("/photos/<name>/<photo>.jpg")
    def photo_image(name, photo):
        path = Dataset(name).image_path(photo)
        return send_file(path) if path.exists() else abort(404)

    @app.delete("/api/photos/<name>/<photo>")
    def delete_photo(name, photo):
        if job.active:
            raise ValueError("Wait for the training to finish before deleting photos")
        Dataset(name).delete(photo)
        return jsonify(ok=True)

    @app.post("/api/train")
    def start_training():
        name = check_name(str(body().get("object", "")))
        if Dataset(name).counts()[0] < MIN_PHOTOS:
            raise ValueError(f"Take at least {MIN_PHOTOS} photos with the object first")
        if importlib.util.find_spec("torch") is None:
            raise ValueError(
                "Training packages are missing. Install requirements-train.txt first"
            )
        if job.active:
            raise ValueError("A training is already running")
        engine.paused = True  # before starting: the job unpauses when it ends
        job.start(name)
        return jsonify(ok=True)

    @app.delete("/api/train")
    def cancel_training():
        job.cancel()
        return jsonify(ok=True)

    return app
