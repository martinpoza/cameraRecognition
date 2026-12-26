"""Run with: python -m camerarec.web --source 1"""

import argparse
import logging
import threading
import webbrowser

from .engine import Engine
from .server import create_app
from .training import TrainingJob


def main() -> None:
    parser = argparse.ArgumentParser(prog="camerarec.web", description=__doc__)
    parser.add_argument("--source", default="0", help="camera number or stream URL")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args()

    engine = Engine(args.source)

    def resume() -> None:
        engine.paused = False

    job = TrainingJob(on_done=engine.reload, on_end=resume)
    app = create_app(engine, job)
    engine.start()
    url = f"http://localhost:{args.port}"
    print(f"Open {url}  (Ctrl+C here to stop)")
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    try:
        app.run(host="127.0.0.1", port=args.port, threaded=True)
    finally:
        job.cancel()
        engine.stop()


if __name__ == "__main__":
    main()
