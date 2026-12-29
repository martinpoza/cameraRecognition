"""HTTP routes. Everything stays on this computer."""

import importlib.util
import json
import uuid
from urllib.parse import urlsplit

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file

from .. import desktop
from ..commands import check_command_name
from ..dataset import Dataset, check_name, list_objects, remove_object
from ..detectors import BUILT_IN, available_detectors, detectors_for
from ..detectors.objects import COCO_LABELS
from ..gestures import GESTURES
from ..models import CUSTOM_DIR
from ..zones import check_zone
from .engine import Engine
from .training import TrainingJob

MIN_PHOTOS = 20  # same as camerarec.train, which is slow to import
MAX_UPLOAD_MB = 40
MAX_SIDE = 1280  # uploaded photos are shrunk to this; training uses less


def create_app(engine: Engine, job: TrainingJob) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    snapshot: dict = {}  # the picture being labelled

    def hold(frame: np.ndarray):
        """Keep a picture until its boxes are drawn and it is saved."""
        key = uuid.uuid4().hex
        snapshot.clear()
        snapshot[key] = frame
        return jsonify(id=key)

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

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"The file is larger than {MAX_UPLOAD_MB} MB"), 413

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

    @app.get("/live")
    def live():
        """What is being seen, as server-sent events."""
        events = (f"data: {json.dumps(live)}\n\n" for live in engine.live())
        return Response(events, mimetype="text/event-stream")

    @app.get("/api/status")
    def status():
        objects = []
        for name in list_objects():
            dataset = Dataset(name)
            with_object, without = dataset.counts()
            results = CUSTOM_DIR / f"{name}.json"
            objects.append(
                {
                    "name": name, "with": with_object, "without": without,
                    "cover": dataset.cover(),
                    "model": json.loads(results.read_text()) if results.exists() else None,
                }
            )
        recorder, book = engine.recorder, engine.commands
        return jsonify(
            commands=book.describe_all(), zones=engine.zones.describe_all(),
            recording=recorder and {
                "name": recorder.name, "state": recorder.state,
                "percent": recorder.percent, "message": recorder.message,
            },
            camera={"source": engine.source, "error": engine.error, "paused": engine.paused,
                    "fps": round(engine.fps, 1)},
            detectors=[
                {"name": name, "on": name in engine.enabled, "built_in": name in BUILT_IN}
                for name in available_detectors()
            ],
            gesture_control=engine.gesture_control, gesture_message=engine.gesture_message,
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

    @app.post("/api/gestures")
    def gestures():
        engine.gesture_control = bool(body().get("on"))
        if engine.gesture_control:
            engine.enabled = engine.enabled | {"hands"}
        return jsonify(ok=True)

    @app.get("/api/programs")
    def programs():
        return jsonify(list(desktop.list_programs()))

    @app.post("/api/commands")
    def change_command():
        data = body()
        engine.commands.set_action(data.get("name"), desktop.check_action(data.get("action")))
        return jsonify(ok=True)

    @app.delete("/api/commands")
    def delete_command():
        engine.commands.delete(body().get("name"))
        return jsonify(ok=True)

    @app.post("/api/recording")
    def start_recording():
        data = body()
        name = check_command_name(str(data.get("name", "")))
        if name in GESTURES:
            raise ValueError(f"'{name}' is a built-in gesture. Choose another name")
        engine.record(
            name, desktop.check_action(data.get("action")), movement=bool(data.get("movement"))
        )
        return jsonify(ok=True)

    @app.delete("/api/recording")
    def cancel_recording():
        if engine.recorder:
            engine.recorder.cancel()
        return jsonify(ok=True)

    @app.get("/api/watchable")
    def watchable():
        """What a zone can watch for: your own objects first."""
        own = [name for name in available_detectors() if name not in BUILT_IN]
        return jsonify(list(dict.fromkeys([*own, "person", "face", "hand", *sorted(COCO_LABELS)])))

    @app.post("/api/zones")
    def save_zone():
        data = body()
        zone = check_zone(data)
        if not detectors_for(zone["label"]) & available_detectors().keys():
            raise ValueError(f"Nothing here can recognise '{zone['label']}'. Train it first")
        zone["action"] = desktop.check_action(data.get("action"))
        engine.add_zone(zone, replace=bool(data.get("replace")))
        return jsonify(ok=True)

    @app.delete("/api/zones")
    def delete_zone():
        engine.zones.delete(body().get("name"))
        return jsonify(ok=True)

    @app.delete("/api/zones/history")
    def clear_zone_history():
        engine.zones.clear(body().get("name"))
        return jsonify(ok=True)

    @app.delete("/api/objects/<name>")
    def delete_object(name):
        if job.active:
            raise ValueError("Wait for the training to finish first")
        engine.enabled = engine.enabled - {name}
        remove_object(name, CUSTOM_DIR)
        return jsonify(ok=True)

    @app.post("/api/snapshot")
    def take_snapshot():
        frame = engine.latest_frame()
        if frame is None:
            raise ValueError("There is no camera picture to use")
        return hold(frame)

    @app.post("/api/upload")
    def upload():
        data = np.frombuffer(request.get_data(), np.uint8)
        # This also turns phone photos the right way up.
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise ValueError("This is not a photo the app can read. Use JPG or PNG")
        scale = MAX_SIDE / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return hold(image)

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
        engine.pause()  # before starting: the job resumes it when it ends
        job.start(name)
        return jsonify(ok=True)

    @app.delete("/api/train")
    def cancel_training():
        job.cancel()
        return jsonify(ok=True)

    return app
