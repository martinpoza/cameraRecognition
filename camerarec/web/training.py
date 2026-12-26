"""Run camerarec.train in its own process, so the page stays responsive."""

import json
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
ACTIVE = ("starting", "loading", "training", "testing")


class TrainingJob:
    def __init__(self, on_done: Callable[[str], None], on_end: Callable[[], None]):
        self.on_done = on_done
        self.on_end = on_end
        self.status: dict = {"state": "idle"}
        self._process: subprocess.Popen | None = None
        self._cancelled = False
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self.status["state"] in ACTIVE

    def start(self, name: str) -> None:
        with self._lock:
            if self.active:
                raise ValueError("A training is already running")
            self._cancelled = False
            self.status = {"state": "starting", "object": name}
            # Lower priority on Windows, so the computer stays usable meanwhile.
            flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
            self._process = subprocess.Popen(
                [sys.executable, "-m", "camerarec.train", name],
                cwd=PROJECT_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", creationflags=flags,
            )
        threading.Thread(target=self._follow, args=(name,), daemon=True).start()

    def cancel(self) -> None:
        if self.active and self._process is not None:
            self._cancelled = True
            self._process.terminate()

    def _follow(self, name: str) -> None:
        last_text = ""
        final = None
        for line in self._process.stdout:
            try:
                update = json.loads(line)
            except json.JSONDecodeError:
                update = None
            if not isinstance(update, dict):
                last_text = line.strip() or last_text
            elif update["state"] in ACTIVE:
                self.status = {"object": name, **update}
            else:
                final = {"object": name, **update}
        self._process.wait()
        self.on_end()
        if final is not None and final["state"] == "done":
            self.on_done(name)
        elif self._cancelled:
            final = {"object": name, "state": "cancelled"}
        elif final is None:
            error = last_text or "Training stopped unexpectedly"
            final = {"object": name, "state": "failed", "error": error}
        self.status = final
