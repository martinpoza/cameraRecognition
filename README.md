# cameraRecognition

Real-time camera recognition in Python: it finds people, faces and everyday
objects, follows each one with a stable id, and draws a box with live information
around it. It runs on an ordinary laptop CPU.

## Run it

Needs Python 3.10 or newer. On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m camerarec.models
.venv\Scripts\python -m camerarec
```

The third command downloads the two pre-trained models (about 20 MB).
In the window, press `S` to save a picture and `Q` to quit.

| Option | Example |
| --- | --- |
| Another camera | `--source 1` |
| Phone as an IP camera | `--source http://PHONE_ADDRESS:PORT/video` |
| Video file | `--source clip.mp4` |
| Only one detector | `--detect faces` |
| Save the annotated video | `--output result.mp4` |

### Choosing the camera

Cameras are numbered from 0, and the app uses camera 0 by default. On a laptop that is
often the built-in one, so a plugged-in webcam is usually camera 1:

```powershell
.venv\Scripts\python -m camerarec --source 1
```

- **"Could not open '1'"**: close other apps that may be using the camera (Teams, Zoom,
  a browser tab) and try again.
- **Wrong camera**: try another number. Numbers can change when a camera is unplugged
  or disabled; if the webcam is the only camera, it is `--source 0`.

## Teach it a new object

**1. Collect photos.** This tool takes photos and labels them as you go:

```powershell
.venv\Scripts\python -m camerarec.collect pen --source 1
```

| Key | Action |
| --- | --- |
| `SPACE` | Freeze the picture, then drag a box around the object: `ENTER` saves, `C` cancels |
| `N` | Save a photo without the object |
| `U` | Undo the last photo of this session |
| `Q` | Quit; run the command again later to add more |

For a useful first model, aim for about 150 photos with the object and 40 without:

- Show exactly one of the object per photo, with a tight box around all of it.
- Vary the angle, distance, background, light, and how your hand covers it.
- Use several different pens, not just one.
- In the photos without it, include lookalikes such as pencils, cables and fingers.

Photos are saved in `data/`, which Git ignores.

**2. Train.** Coming next in v0.2.

## How it works

```
source  ->  detectors  ->  tracker  ->  overlay
webcam      objects        stable ids   boxes and info
phone       faces
video
```

Each stage only knows the shared types in `camerarec/types.py`. To add a detector,
write a class with a `detect(frame)` method that returns `Detection` objects and
register it in `camerarec/detectors/__init__.py`.

## Roadmap

- [x] **v0.1** Detect objects and faces, track them, show information
- [ ] **v0.2** Train a custom detector for a new object (a pen)
- [ ] **v0.3** Recognise enrolled people by face, with their consent
- [ ] **v0.4** Body pose, and simple actions such as sitting, walking or waving
- [ ] **v0.5** Recognise enrolled people by the way they walk (gait)
- [ ] **v0.6** Event history and a web dashboard

## Current limits

- Objects are limited to the 80 COCO classes (person, cup, bottle, cell phone,
  book, scissors...). A pen is not one of them.
- Faces are detected, not identified.
- Tracking uses box overlap only, so ids can change after a long occlusion or
  very fast movement.

## Privacy

Frames are processed on your computer and are only stored when you press `S` or use
`--output`. The `captures/` and `data/` folders are ignored by Git.

## Tests

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Credits

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache 2.0): object detection
- [YuNet, from OpenCV Zoo](https://github.com/opencv/opencv_zoo) (MIT): face detection
