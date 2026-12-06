import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.counting import LineCounter

LINE = [[0, 100], [400, 100]]
NAMES = {"forward": "inbound", "reverse": "outbound"}


def cross(counter, tid, ys, cls="car"):
    events = [counter.update(tid, cls, (200, y)) for y in ys]
    return [e for e in events if e]


def test_forward_crossing_counted_once():
    c = LineCounter(LINE, NAMES)
    events = cross(c, 1, [40, 70, 130, 170, 60])
    assert len(events) == 1
    assert events[0]["direction"] == "inbound"
    assert c.totals()["total"] == 1


def test_reverse_crossing():
    c = LineCounter(LINE, NAMES)
    events = cross(c, 2, [180, 140, 60], cls="truck")
    assert events[0]["direction"] == "outbound"
    assert c.totals()["truck:outbound"] == 1


def test_no_crossing_no_count():
    c = LineCounter(LINE, NAMES)
    assert cross(c, 3, [10, 30, 55]) == []
    assert c.totals()["total"] == 0


def test_movement_beside_line_end_not_counted():
    c = LineCounter(LINE, NAMES)
    events = [c.update(4, "car", (600, y)) for y in (40, 160)]
    assert [e for e in events if e] == []
