"""Command line app. Run with: python -m camerarec"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from .actions import ActionReader
from .detectors import available_detectors, detect_all
from .overlay import draw_status, draw_tracks
from .source import FrameSource
from .tracker import IouTracker

WINDOW = "camerarec"


def parse_args() -> argparse.Namespace:
    names = list(available_detectors())
    parser = argparse.ArgumentParser(prog="camerarec", description=__doc__)
    parser.add_argument(
        "--source", default="0", help="camera number, stream URL or video path"
    )
    parser.add_argument(
        "--detect", nargs="+", choices=names, default=names,
        help="which detectors to run (default: all)",
    )
    parser.add_argument("--output", help="also save the annotated video to this .mp4")
    parser.add_argument("--no-window", action="store_true", help="do not open a window")
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    available = available_detectors()
    detectors = {name: available[name]() for name in args.detect}
    source = FrameSource(args.source)
    tracker = IouTracker()
    actions = ActionReader()
    writer = None
    frames = 0
    fps = 0.0
    started = previous = time.perf_counter()
    try:
        while (frame := source.read()) is not None:
            # Video files use their own clock, so ages are right at any speed.
            now = time.perf_counter() if source.is_live else frames / source.fps
            tracks = tracker.update(detect_all(detectors, frame), now)
            actions.update(tracks, now)
            draw_tracks(frame, tracks)

            current = time.perf_counter()
            instant = 1 / max(current - previous, 1e-6)
            fps = instant if frames == 0 else 0.9 * fps + 0.1 * instant
            previous = current
            frames += 1
            draw_status(frame, f"{fps:.1f} FPS | {len(tracks)} tracked | S save, Q quit")

            if args.output:
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    codec = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.output, codec, source.fps, size)
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not write to '{args.output}'")
                writer.write(frame)

            if not args.no_window:
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    save_capture(frame)
                closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                if key == ord("q") or closed:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    print(f"{frames} frames in {elapsed:.1f}s ({frames / elapsed:.1f} FPS)")


def save_capture(frame) -> None:
    folder = Path("captures")
    folder.mkdir(exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}.png"
    cv2.imwrite(str(path), frame)
    print(f"Saved {path}")


def main() -> None:
    try:
        run(parse_args())
    except (RuntimeError, FileNotFoundError) as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()
