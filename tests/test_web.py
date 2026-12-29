import time

import cv2
import numpy as np
import pytest

from camerarec import dataset
from camerarec.web import engine as engine_module
from camerarec.web import server, training
from camerarec.web.engine import Engine


@pytest.fixture
def web(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "CUSTOM_DIR", tmp_path / "custom")
    engine = Engine("0")  # never started, so no camera is opened
    engine._frame = np.zeros((100, 200, 3), np.uint8)
    job = training.TrainingJob(on_done=engine.reload, on_end=lambda: None)
    client = server.create_app(engine, job).test_client()
    client.engine, client.job = engine, job
    return client


def save(web, boxes, name="pen"):
    key = web.post("/api/snapshot", json={}).json["id"]
    assert web.get(f"/api/snapshot/{key}.jpg").status_code == 200
    return web.post("/api/photos", json={"object": name, "snapshot": key, "boxes": boxes})


def test_label_list_and_delete(web):
    photo = save(web, [[0.1, 0.1, 0.5, 0.5]]).json["photo"]
    save(web, [])
    status = web.get("/api/status").json
    assert [(o["with"], o["without"]) for o in status["objects"]] == [(1, 1)]
    assert len(web.get("/api/photos/pen").json) == 2
    assert web.get(f"/photos/pen/{photo}.jpg").mimetype == "image/jpeg"
    assert web.delete(f"/api/photos/pen/{photo}").status_code == 200
    assert web.get(f"/photos/pen/{photo}.jpg").status_code == 404


def test_bad_photos_are_rejected(web):
    assert save(web, [[0.1, 0.1, 0.5]]).status_code == 400
    assert save(web, [[0.5, 0.1, 0.1, 0.5]]).status_code == 400
    assert save(web, [], name="../x").status_code == 400
    assert save(web, [], name="faces").status_code == 400
    old = {"object": "pen", "snapshot": "old", "boxes": []}
    assert web.post("/api/photos", json=old).status_code == 400


def test_other_sites_are_blocked(web):
    assert web.get("/api/status", headers={"Host": "evil.example"}).status_code == 403
    assert web.get("/stream", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_camera_source_cannot_be_a_file(web):
    assert web.post("/api/camera", json={"source": "C:/secret.mp4"}).status_code == 400
    assert web.post("/api/camera", json={"source": "2"}).status_code == 200
    assert web.engine.source == "2"


def test_training_needs_enough_photos(web):
    response = web.post("/api/train", json={"object": "pen"})
    assert response.status_code == 400
    assert "20 photos" in response.json["error"]


@pytest.mark.parametrize(
    "script, state",
    [
        ("import json; print(json.dumps({'state': 'done', 'results': {}}))", "done"),
        ("raise RuntimeError('boom')", "failed"),
        ("import time; time.sleep(30)", "cancelled"),
    ],
)
def test_training_job_outcomes(monkeypatch, script, state):
    real = training.subprocess.Popen
    monkeypatch.setattr(
        training.subprocess, "Popen",
        lambda args, **options: real([args[0], "-c", script], **options),
    )
    events = []
    job = training.TrainingJob(on_done=events.append, on_end=lambda: events.append("end"))
    job.start("pen")
    if state == "cancelled":
        job.cancel()
    deadline = time.time() + 15
    while job.active and time.time() < deadline:
        time.sleep(0.02)
    assert job.status["state"] == state
    assert events == (["end", "pen"] if state == "done" else ["end"])
    if state == "failed":
        assert "boom" in job.status["error"]


def test_uploaded_photo_is_shrunk_and_can_be_labelled(web):
    jpeg = cv2.imencode(".jpg", np.zeros((3000, 4000, 3), np.uint8))[1].tobytes()
    key = web.post("/api/upload", data=jpeg).json["id"]
    photo = {"object": "pen", "snapshot": key, "boxes": [[0.1, 0.1, 0.5, 0.5]]}
    name = web.post("/api/photos", json=photo).json["photo"]
    assert dataset.Dataset("pen").read(name).shape == (960, 1280, 3)


@pytest.mark.parametrize("data", [b"", b"not a photo"])
def test_unreadable_upload_is_rejected(web, data):
    response = web.post("/api/upload", data=data)
    assert response.status_code == 400
    assert "JPG or PNG" in response.json["error"]


def test_huge_upload_is_rejected(web, monkeypatch):
    web.application.config["MAX_CONTENT_LENGTH"] = 10
    response = web.post("/api/upload", data=b"x" * 11)
    assert response.status_code == 413
    assert "larger than" in response.json["error"]


def test_camera_is_released_while_training_and_comes_back(monkeypatch):
    opened, closed = [], []

    class Camera:
        def __init__(self, source):
            opened.append(source)

        def read(self):
            time.sleep(0.005)
            return np.zeros((10, 10, 3), np.uint8)

        def close(self):
            closed.append(True)

    def wait(condition):
        deadline = time.time() + 5
        while not condition() and time.time() < deadline:
            time.sleep(0.01)
        assert condition()

    monkeypatch.setattr(engine_module, "FrameSource", Camera)
    engine = Engine("1")
    engine.enabled = set()
    engine.start()
    wait(lambda: engine.latest_frame() is not None)
    engine.pause()
    wait(lambda: closed == [True] and engine.latest_frame() is None)
    assert opened == ["1"]
    engine.resume()
    wait(lambda: opened == ["1", "1"] and engine.latest_frame() is not None)
    engine.stop()
    assert len(closed) == 2


def test_missing_camera_does_not_block_pause_and_resume(monkeypatch):
    attempts = []

    def missing(source):
        attempts.append(source)
        raise RuntimeError("no camera")

    monkeypatch.setattr(engine_module, "FrameSource", missing)
    engine = Engine("1")
    engine.start()
    for expected in (1, 2):
        deadline = time.time() + 5
        while engine.error is None and time.time() < deadline:
            time.sleep(0.01)
        assert engine.error == "no camera" and len(attempts) == expected
        engine.pause()
        assert engine.error is None
        time.sleep(0.05)
        assert engine.error is None
        engine.resume()
    engine.stop()
    assert not engine._thread.is_alive()


def test_gesture_control_can_be_turned_off_and_needs_hands(web):
    assert web.get("/api/status").json["gesture_control"] is True
    web.engine.enabled = set()
    assert web.post("/api/gestures", json={"on": True}).status_code == 200
    assert web.engine.gesture_control and web.engine.enabled == {"hands"}
    web.post("/api/gestures", json={"on": False})
    assert web.get("/api/status").json["gesture_control"] is False


def test_gesture_photo_is_the_picture_without_drawings(web, monkeypatch, tmp_path):
    monkeypatch.setattr(engine_module, "CAPTURES_DIR", tmp_path / "captures")
    web.engine._raw = np.full((20, 30, 3), 90, np.uint8)
    web.engine._save_photo()
    name = web.engine.gesture_message.removeprefix("Saved ")
    saved = cv2.imread(str(tmp_path / "captures" / name))
    assert saved.shape == (20, 30, 3)
    assert abs(int(saved.mean()) - 90) <= 2
    monkeypatch.setattr(engine_module, "CAPTURES_DIR", tmp_path / "missing" / "captures")
    web.engine._save_photo()
    assert "Could not save" in web.engine.gesture_message


def test_commands_can_be_changed_recorded_and_deleted(web):
    commands = {c["name"]: c for c in web.get("/api/status").json["commands"]}
    assert commands["thumbs up"]["action"] == {"kind": "volume", "value": "up"}
    mute = {"kind": "volume", "value": "mute"}
    assert web.post("/api/commands", json={"name": "fist", "action": mute}).status_code == 200
    assert web.engine.commands.action("fist") == mute
    assert web.post("/api/commands", json={"name": "nope", "action": mute}).status_code == 400
    assert web.post("/api/recording", json={"name": "fist", "action": mute}).status_code == 400
    bad = {"kind": "open", "value": "C:/Windows/System32/cmd.exe"}
    assert web.post("/api/recording", json={"name": "x", "action": bad}).status_code == 400
    assert web.post("/api/recording", json={"name": "spider", "action": mute}).status_code == 200
    assert web.get("/api/status").json["recording"]["state"] == "countdown"
    assert web.post("/api/recording", json={"name": "y", "action": mute}).status_code == 400
    web.delete("/api/recording")
    assert web.get("/api/status").json["recording"]["state"] == "failed"
    web.engine.commands.add("spider", np.zeros((1, 21, 2)), mute)
    assert web.delete("/api/commands", json={"name": "spider"}).status_code == 200
    assert web.delete("/api/commands", json={"name": "spider"}).status_code == 400


def test_removed_object_is_hidden_but_its_files_are_kept(web, tmp_path):
    photo = save(web, [[0.1, 0.1, 0.5, 0.5]]).json["photo"]
    (tmp_path / "custom").mkdir()
    (tmp_path / "custom" / "pen.onnx").write_bytes(b"model")
    assert web.delete("/api/objects/pen").status_code == 200
    assert web.get("/api/status").json["objects"] == []
    assert len(list((tmp_path / "data" / "_removed").glob(f"pen-*/images/{photo}.jpg"))) == 1
    kept, = (tmp_path / "custom" / "_removed").glob("pen-*.onnx")
    assert kept.read_bytes() == b"model"
    assert not list((tmp_path / "custom").glob("*.onnx"))


def test_zones_can_be_made_changed_and_deleted(web):
    zone = {
        "name": "desk", "kind": "area", "label": "person", "when": "in",
        "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]], "action": {"kind": "sound"},
    }
    assert web.post("/api/zones", json=zone).status_code == 200
    assert web.post("/api/zones", json=zone).status_code == 400  # the name is taken
    assert web.post("/api/zones", json=zone | {"when": "out", "replace": True}).status_code == 200
    saved, = web.get("/api/status").json["zones"]
    assert saved["when"] == "out" and saved["action"]["kind"] == "sound"
    assert web.post("/api/zones", json=zone | {"name": "x", "label": "unicorn"}).status_code == 400
    bad = {"kind": "open", "value": "C:/Windows/System32/cmd.exe"}
    assert web.post("/api/zones", json=zone | {"name": "x", "action": bad}).status_code == 400
    names = web.get("/api/watchable").json
    assert "person" in names and len(names) == len(set(names))
    assert web.delete("/api/zones/history", json={"name": "desk"}).status_code == 200
    assert web.delete("/api/zones", json={"name": "desk"}).status_code == 200
    assert web.delete("/api/zones", json={"name": "desk"}).status_code == 400
