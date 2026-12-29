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

The third command downloads the pre-trained models (about 55 MB).
In the window, press `S` to save a picture and `Q` to quit.

| Option | Example |
| --- | --- |
| Another camera | `--source 1` |
| Phone as an IP camera | `--source http://PHONE_ADDRESS:PORT/video` |
| Video file | `--source clip.mp4` |
| Only some detectors | `--detect pose hands` |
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

## Body pose and hand gestures

- **pose** draws a skeleton on each person and says whether they are standing, sitting,
  walking, waving or raising their hands. The legs must be visible for the first three.
- **hands** draws the fingers and names the gesture: open hand, fist, pointing, victory,
  thumbs up, thumbs down, rock or ok.

The rules are in `camerarec/actions.py` and `camerarec/gestures.py`. They are plain
geometry on the detected points, so they need no training.

## Teach it a command

A command is a hand pose you hold, or a movement you make, that does something. Start the
web page and choose **Hand commands**:

```powershell
.venv\Scripts\python -m camerarec.web --source 1
```

1. Choose **Hold a pose**, name it and choose what it does: volume, music, a keyboard shortcut, opening a
   website or a Start menu program, or saving a photo in `captures/`.
2. Press **Record my hand**. After a countdown, hold the pose for a few seconds and tilt
   your hand a little.
3. Lower your hand, then hold the pose for almost a second to run the command.

The built-in gestures can be given actions too. At first, thumbs up and down change the
volume and victory saves a photo. Turn **Commands** off to only see the names.

For a movement, such as a swipe, a circle or closing your hand, choose **Make a movement**
and press **Record 5 times**. Start with your hand still, make the movement, and hold still
again; the page says when to bring your hand back. After a movement runs, others are ignored
for about a second, so that the way back does not count as the opposite swipe.

No long training is needed: the 21 points of the hand are centred, scaled and compared with
the 40 recorded examples (`camerarec/commands.py`). The page warns when two poses are too
alike. Only those points are saved, in `data/commands.json`, never pictures.

A movement is kept as 16 moments, each with the place of the hand and the shape of its
fingers (`camerarec/movements.py`). They are compared with dynamic time warping, so it can
be faster, slower, bigger or further away than when it was recorded. While a hand is in view,
the other detectors only look at one of every four pictures, so that the hand is not missed.

## Teach it a new object

Everything happens on a local web page: watch the camera, label photos and train.

```powershell
.venv\Scripts\python -m pip install -r requirements-train.txt
.venv\Scripts\python -m camerarec.web --source 1
```

The first command is only needed once. The page opens at <http://localhost:8000>.

1. Choose **Objects** (or **+ Add object** under the camera) and add its name, such as `pen`.
2. **Photos**: press `Space`, drag a tight box around the object, press `Enter`. If the
   object is not in the picture, press `N` instead.
   You can also press **Upload** to label JPG, PNG or WebP files, several at once.
3. **Train**: press the button. When it finishes, the camera starts recognising the
   object.

Click an object to open its photos and training, and click it again to close them.

**Remove** takes an object off the page. Its photos and model are moved to `data/_removed/`
and `models/custom/_removed/`, not deleted.

Training unlocks at 20 photos, but aim for about 150 with the object and 40 without:

- Vary the angle, distance, background, light, and how your hand covers it.
- Use several different pens, not just one.
- In the photos without it, include lookalikes such as pencils, cables and fingers.

Training runs on the CPU. As a guide, 190 photos take roughly 15 to 20 minutes on a
laptop with an i7-10510U. Keep it plugged in: on battery, both training and live
recognition can be about half as fast. Training needs no camera: the page switches
it off meanwhile. The app asks Windows not to sleep while training, but closing the lid or
running on battery can still put it to sleep, which freezes training until it wakes up.
 About 20% of the photos are kept out of training, and the page
shows how many objects the model found in those.

### How training works

It fine-tunes SSDLite MobileNetV3, which already knows 80 objects, so it needs far fewer
photos than starting from zero. The result is exported to ONNX in `models/custom/`, and
the test runs on that exported file, exactly as the app uses it.

## Zones

A zone is a place on the picture that notices what enters, leaves or crosses it. On the web
page, choose **Zones**:

1. Press **+ Area** and drag a box on the camera, then drag its corners to fit the place. Or
   press **+ Line** and drag a line, such as across a door. Its arrow points to what counts
   as in.
2. Choose what to watch for (a person, a face, a hand, an everyday object or one you
   trained) and when it should tell you.
3. Optionally, choose something else to do: a warning sound, a photo, a shortcut...

The camera shows how many are inside each area, and how many crossed each line today. Click
a zone to change it or to see what happened in it.

A thing is where the middle of its box is. Areas count what is inside instead of following
ids, so losing something for a moment is not taken as leaving: entering takes 0.4 seconds to
count and leaving 1.5. Something must go a little past a line to count, so trembling on it
does not. The rules are in `camerarec/zones.py`.

## How it works

```
source  ->  detectors  ->  tracker  ->  overlay
webcam      objects        stable ids   boxes and info
phone       faces          actions      skeletons
video       pose, hands    gestures     zones
            your own
```

Each stage only knows the shared types in `camerarec/types.py`. To add a detector,
write a class with a `detect(frame)` method that returns `Detection` objects and
register it in `camerarec/detectors/__init__.py`. Models you train are found automatically.

## Roadmap

- [x] **v0.1** Detect objects and faces, track them, show information
- [x] **v0.2** Local web page to label photos and train new objects
- [x] **v0.3** Body pose with actions, and hand gestures that control the computer
- [x] **v0.4** Record your own hand poses and choose what each one does
- [x] **v0.5** Record hand movements as commands too
- [x] **v0.6** Zones that tell when something enters, leaves or crosses, with a history
- [ ] Charts of what happened in each zone
- [ ] **v0.7** Recognise enrolled people by face, with their consent
- [ ] **v0.8** Recognise enrolled people by the way they walk (gait)

## Current limits

- Objects are limited to the 80 COCO classes (person, cup, bottle, cell phone,
  book, scissors...). For anything else,
  such as a pen, train your own.
- Each trained object is a separate model, so every one you add lowers the speed a little.
- Commands work with the hand and direction you recorded. Very fast movements blur the hand
  and can be missed. Volume, music and shortcuts only work on Windows.
- Faces are detected, not identified.
- Tracking uses box overlap only, so ids can change after a long occlusion or
  very fast movement. A line can then miss a crossing.
- Zones stay fixed on the picture: if the camera moves, draw them again.

## Privacy

Frames are processed on your computer and are only stored when you press `S`, use
`--output`, save a training photo, or choose saving a photo for a command or zone. The
history of a zone is only text (time, zone, and what entered or left), in
`data/zone-events.jsonl`; **Clear** on the page deletes it. The web page only accepts connections from this
computer. The `captures/` and `data/` folders are ignored by Git.

## Tests

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt -r requirements-train.txt
.venv\Scripts\python -m pytest
```

## Credits

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache 2.0): object detection
- [YuNet, from OpenCV Zoo](https://github.com/opencv/opencv_zoo) (MIT): face detection
- [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) (Apache 2.0): body pose
- [MediaPipe palm and hand models, from OpenCV Zoo](https://github.com/opencv/opencv_zoo) (Apache 2.0): hands
- [SSDLite MobileNetV3, from torchvision](https://github.com/pytorch/vision) (BSD 3-Clause): starting point for training
