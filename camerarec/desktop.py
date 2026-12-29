"""What a gesture can do on this computer: volume, music, shortcuts, open things.
Zones can do the same.

An action is {"kind": ..., "value": ...}. The kinds are none, photo, sound, volume,
media, keys and open.
"""

import os
import sys
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit

VOLUME = {"mute": 0xAD, "down": 0xAE, "up": 0xAF}
MEDIA = {"next": 0xB0, "previous": 0xB1, "play": 0xB3}
MODIFIERS = {"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B}
KEYS = {
    **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"},
    **{f"f{n}": 0x6F + n for n in range(1, 13)},
    "space": 0x20, "enter": 0x0D, "tab": 0x09, "esc": 0x1B, "backspace": 0x08,
    "delete": 0x2E, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
}
# Keys that Windows expects to be marked as "extended".
EXTENDED = {0x5B, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2E}


def parse_shortcut(text: str) -> list[int]:
    """"ctrl+shift+s" to key codes, in the order they are pressed."""
    *modifiers, key = (part.strip() for part in text.lower().split("+"))
    if key not in KEYS or any(m not in MODIFIERS for m in modifiers):
        raise ValueError("Write the shortcut like ctrl+shift+s, alt+tab, right or f5")
    return [*(MODIFIERS[m] for m in modifiers), KEYS[key]]


def list_programs() -> dict[str, Path]:
    """Programs in the Start menu, by name."""
    programs = {}
    for variable in ("PROGRAMDATA", "APPDATA"):
        if folder := os.environ.get(variable):
            menu = Path(folder) / "Microsoft/Windows/Start Menu/Programs"
            programs |= {path.stem: path for path in menu.rglob("*.lnk")}
    return dict(sorted(programs.items(), key=lambda item: item[0].lower()))


def _is_website(value: str) -> bool:
    try:
        parts = urlsplit(value)
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


def check_action(action: object) -> dict:
    """Return a clean copy, or raise ValueError saying what is wrong."""
    if not isinstance(action, dict):
        raise ValueError("Choose what the command does")
    kind, value = action.get("kind"), str(action.get("value") or "").strip()
    if kind in ("none", "photo", "sound"):
        return {"kind": kind, "value": ""}
    if (kind == "volume" and value in VOLUME) or (kind == "media" and value in MEDIA):
        return {"kind": kind, "value": value}
    if kind == "keys":
        parse_shortcut(value)
        return {"kind": kind, "value": value.lower()}
    if kind == "open":
        # Only websites and Start menu programs: never a path or command line.
        if not _is_website(value) and value not in list_programs():
            raise ValueError("Write a website starting with https://, or pick a program")
        return {"kind": kind, "value": value}
    raise ValueError("Choose what the command does")


def press(keys: list[int]) -> None:
    """Press keys together, as on the keyboard."""
    if sys.platform != "win32":
        raise OSError("Pressing keys only works on Windows")
    import ctypes

    send = ctypes.windll.user32.keybd_event
    for key in keys:
        send(key, 0, int(key in EXTENDED), 0)
    for key in reversed(keys):
        send(key, 0, int(key in EXTENDED) | 2, 0)


def play_sound() -> None:
    """The warning sound of Windows. It does not wait for it to end."""
    if sys.platform != "win32":
        raise OSError("Sounds only work on Windows")
    import winsound

    winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)


def run(action: dict) -> str:
    """Do it, and return a short text saying what was done. Photos are not done here."""
    kind, value = action["kind"], action["value"]
    if kind == "sound":
        play_sound()
        return "Played a sound"
    if kind == "volume":
        press([VOLUME[value]])
        return "Mute" if value == "mute" else f"Volume {value}"
    if kind == "media":
        press([MEDIA[value]])
        return {"play": "Play / pause", "next": "Next song", "previous": "Previous song"}[value]
    if kind == "keys":
        press(parse_shortcut(value))
        return f"Pressed {value}"
    if _is_website(value):
        webbrowser.open(value)
    else:
        path = list_programs().get(value)
        if path is None:
            raise OSError(f"{value} is no longer in the Start menu")
        os.startfile(path)
    return f"Opened {value}"
