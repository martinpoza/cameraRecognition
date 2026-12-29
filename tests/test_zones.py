import json

import numpy as np
import pytest

from camerarec import desktop, overlay
from camerarec.detectors import detectors_for
from camerarec.types import Detection, Track
from camerarec.web.engine import Engine
from camerarec.zones import AreaWatch, LineWatch, ZoneBook, check_zone

BOX = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]
INSIDE, OUTSIDE = np.array([0.5, 0.5]), np.array([0.1, 0.1])
NOTHING = {"kind": "none", "value": ""}
DESK = {"name": "desk", "kind": "area", "points": BOX, "label": "cup", "when": "both"}


def play(watch, *steps):
    """Each step is (seconds, places) at 10 pictures per second."""
    events, now = [], getattr(watch, "clock", 0.0)
    for seconds, places in steps:
        for _ in range(round(seconds * 10)):
            now += 0.1
            events += watch.update(dict(enumerate(places)), now)
    watch.clock = now
    return events


def test_area_tells_when_something_enters_and_leaves():
    watch = AreaWatch(BOX)
    assert play(watch, (3, [OUTSIDE]), (1, [INSIDE]), (3, [OUTSIDE])) == ["in", "out"]


def test_what_is_already_there_did_not_enter_but_can_leave():
    watch = AreaWatch(BOX)
    assert play(watch, (4, [INSIDE])) == []
    assert watch.inside == 1
    assert play(watch, (3, [])) == ["out"]


def test_area_ignores_short_misses_and_misreads():
    watch = AreaWatch(BOX)
    assert play(watch, (3, [INSIDE]), (1, []), (1, [INSIDE]), (0.2, [INSIDE] * 2), (2, [INSIDE])) == []


def test_new_id_in_the_same_place_is_not_an_event():
    watch = AreaWatch(BOX)
    for n in range(60):
        assert watch.update({n // 7: INSIDE}, n / 10) == []


def test_area_counts_several():
    watch = AreaWatch(BOX)
    assert play(watch, (3, []), (1, [INSIDE] * 3), (3, [INSIDE])) == ["in"] * 3 + ["out"] * 2


@pytest.mark.parametrize("step", [0.01, 0.05, 0.3])
def test_line_counts_each_way(step):
    watch = LineWatch([[0.5, 1], [0.5, 0]])  # drawn upwards: in is to the right
    there = [np.array([x, 0.5]) for x in np.arange(0.2, 0.81, step)]
    path = [*there, *there[::-1]]
    events = [e for n, p in enumerate(path) for e in watch.update({1: p}, n / 10)]
    assert events == ["in", "out"]


def test_line_ignores_trembling_and_passing_beside_it():
    watch = LineWatch([[0.5, 0.6], [0.5, 0.4]])
    trembling = [np.array([0.5 + 0.015 * (-1) ** n, 0.5]) for n in range(30)]
    beside = [np.array([x, 0.1]) for x in np.arange(0.2, 0.8, 0.05)]
    for path in (trembling, beside):
        assert [e for n, p in enumerate(path) for e in watch.update({1: p}, n / 10)] == []


def test_two_things_crossing_at_once():
    watch = LineWatch([[0.5, 1], [0.5, 0]])
    events = []
    for n, x in enumerate(np.arange(0.2, 0.8, 0.05)):
        places = {1: np.array([x, 0.3]), 2: np.array([1 - x, 0.7])}
        events += watch.update(places, n / 10)
    assert sorted(events) == ["in", "out"]


def cup(x, y, key=1):
    return Track(key, Detection("cup", 0.9, (x - 5, y - 5, x + 5, y + 5)), 0, 0)


def run_book(book, start, seconds, tracks, looking=True):
    return [
        what for n in range(round(seconds * 10))
        for _, what in book.update(tracks, lambda _: looking, (200, 100), start + n / 10)
    ]


def test_book_keeps_zones_and_history(tmp_path):
    book = ZoneBook(tmp_path)
    book.save(DESK | {"action": NOTHING}, replace=False)
    with pytest.raises(ValueError, match="already"):
        book.save(DESK | {"action": NOTHING}, replace=False)
    assert run_book(book, 0, 3, [cup(20, 10)]) == []
    assert run_book(book, 3, 1, [cup(100, 50)]) == ["in"]
    with (tmp_path / "zone-events.jsonl").open("a") as file:
        file.write('{"at": "20')  # the computer went off while writing
    zone, = ZoneBook(tmp_path).describe_all()
    assert (zone["in"], zone["out"], zone["watching"]) == (1, 0, False)
    assert zone["recent"][0]["what"] == "in"
    book.clear("desk")
    assert ZoneBook(tmp_path).describe_all()[0]["recent"] == []
    book.delete("desk")
    assert ZoneBook(tmp_path).zones == {}


def test_totals_are_of_today_only(tmp_path):
    ZoneBook(tmp_path).save(DESK | {"action": NOTHING}, replace=False)
    old = {"at": "2020-01-01T10:00:00", "zone": "desk", "label": "cup", "what": "in"}
    (tmp_path / "zone-events.jsonl").write_text(json.dumps(old) + "\n")
    zone, = ZoneBook(tmp_path).describe_all()
    assert zone["in"] == 0 and len(zone["recent"]) == 1


def test_turning_a_detector_off_is_not_leaving(tmp_path):
    book = ZoneBook(tmp_path)
    book.save(DESK | {"action": NOTHING}, replace=False)
    assert run_book(book, 0, 3, [cup(100, 50)]) == []
    assert run_book(book, 3, 3, [], looking=False) == []
    assert run_book(book, 6, 3, [cup(100, 50)]) == []


@pytest.mark.parametrize("change", [
    {"points": BOX[:2]}, {"points": [[0, 0], [0.01, 0], [0.01, 0.01]]}, {"points": None},
    {"points": [[0, 0], [2, 0], [2, 2]]}, {"points": [[0, 0], [float("nan"), 0], [1, 1]]},
    {"kind": "circle"}, {"when": "later"}, {"label": ""}, {"name": "../x"},
    {"kind": "line", "points": [[0.5, 0.5], [0.51, 0.5]]},
])
def test_bad_zones_are_rejected(change):
    assert check_zone(DESK)["points"] == BOX
    with pytest.raises(ValueError):
        check_zone(DESK | change)


def test_detectors_for_labels():
    assert detectors_for("person") == {"objects", "pose"}
    assert detectors_for("cup") == {"objects"}
    assert detectors_for("hand") == {"hands"}
    assert detectors_for("magic-card") == {"magic-card"}


def test_engine_tells_and_acts_but_not_too_often(monkeypatch, tmp_path):
    monkeypatch.setattr("camerarec.dataset.DATA_DIR", tmp_path)
    done = []
    monkeypatch.setattr(desktop, "run", lambda action: done.append(action["kind"]) or "Played")
    engine = Engine("0")
    engine.enabled = set()
    engine.add_zone(DESK | {"when": "out", "action": {"kind": "sound", "value": ""}}, False)
    assert engine.enabled == {"objects"}  # turned on, or it would never see the cup

    def watch(start, seconds, tracks):
        for n in range(round(seconds * 10)):
            engine._watch_zones(tracks, start + n / 10, (200, 100))

    watch(0, 3, [])
    watch(3, 1, [cup(100, 50)])
    assert engine.gesture_message == "" and done == []  # only leaving was asked for
    watch(4, 2, [])
    assert engine.gesture_message == "cup left desk" and done == ["sound"]
    watch(6, 0.8, [cup(100, 50)])
    watch(6.8, 1.8, [])
    assert done == ["sound"]  # counted, but too soon to act again
    assert engine.zones.describe_all()[0]["out"] == 2


def test_drawing_zones():
    zones = [
        DESK | {"inside": 1, "in": 0, "out": 0},
        DESK | {"name": "door", "kind": "line", "points": [[0, 0], [1, 1]], "in": 2, "out": 1},
    ]
    frame = np.zeros((240, 320, 3), np.uint8)
    overlay.draw_zones(frame, zones, {"desk"}, 1.5)
    assert frame.any()
    untouched = np.full((240, 320, 3), 9, np.uint8)
    overlay.draw_zones(untouched, [], set())
    assert (untouched == 9).all()
