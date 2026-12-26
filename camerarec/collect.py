"""Take and label training photos of a new object.

Run with: python -m camerarec.collect pen --source 1

Photos go to data/<object>/images and labels to data/<object>/labels, in YOLO
format: one "class x_center y_center width height" line per object, from 0 to 1.
An empty label file means the object is not in the photo.
"""

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .overlay import draw_status
from .source import FrameSource

DATA_DIR = Path("data")
WINDOW = "collect"


class Dataset:
    def __init__(self, folder: Path):
        self.images = folder / "images"
        self.labels = folder / "labels"
        self.images.mkdir(parents=True, exist_ok=True)
        self.labels.mkdir(parents=True, exist_ok=True)

    def add(self, frame: np.ndarray, box: tuple[int, int, int, int] | None) -> Path:
        """Save a photo. `box` is x, y, width, height in pixels, or None."""
        name = f"{datetime.now():%Y%m%d-%H%M%S-%f}"
        image = self.images / f"{name}.jpg"
        if not cv2.imwrite(str(image), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"Could not write '{image}'")
        line = ""
        if box is not None:
            x, y, w, h = box
            height, width = frame.shape[:2]
            values = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
            line = "0 " + " ".join(f"{value:.6f}" for value in values) + "\n"
        self.label_for(image).write_text(line)
        return image

    def label_for(self, image: Path) -> Path:
        return self.labels / f"{image.stem}.txt"

    def remove(self, image: Path) -> None:
        image.unlink()
        self.label_for(image).unlink()

    def counts(self) -> tuple[int, int]:
        """Photos with the object, and photos without it."""
        sizes = [label.stat().st_size for label in self.labels.glob("*.txt")]
        with_object = sum(size > 0 for size in sizes)
        return with_object, len(sizes) - with_object


def run(name: str, source_name: str) -> None:
    dataset = Dataset(DATA_DIR / name)
    source = FrameSource(source_name)
    added: list[Path] = []  # only this session's photos can be undone
    try:
        while (frame := source.read()) is not None:
            with_object, without = dataset.counts()
            view = frame.copy()
            draw_status(
                view,
                f"{with_object} with {name}, {without} without | "
                f"SPACE photo, N no {name}, U undo, Q quit",
            )
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                view = frame.copy()
                draw_status(view, f"Drag a box around the {name}. ENTER save, C cancel")
                box = cv2.selectROI(WINDOW, view, showCrosshair=False)
                if box[2] > 0 and box[3] > 0:
                    added.append(dataset.add(frame, box))
            elif key == ord("n"):
                added.append(dataset.add(frame, None))
            elif key == ord("u") and added:
                dataset.remove(added.pop())
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        source.close()
        cv2.destroyAllWindows()
    with_object, without = dataset.counts()
    print(f"{DATA_DIR / name}: {with_object} with {name}, {without} without")


def object_name(value: str) -> str:
    if not value.replace("-", "").replace("_", "").isalnum():
        raise argparse.ArgumentTypeError("use only letters, numbers, - and _")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(prog="camerarec.collect", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", type=object_name, help="object to photograph, e.g. pen")
    parser.add_argument("--source", default="0", help="camera number or stream URL")
    args = parser.parse_args()
    try:
        run(args.name, args.source)
    except RuntimeError as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()
