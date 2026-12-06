import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.events import EventDetector, TrackHistory

ZONE = [[0, 0], [100, 0], [100, 100], [0, 100]]


def history(points):
    h = TrackHistory()
    for ts, (x, y) in points:
        h.add(ts, (x, y), (x, y + 30))
    return h


def test_wrong_way_detected():
    det = EventDetector(expected_direction=(0, 1))
    h = history([(0, (200, 300)), (1, (200, 220)), (3, (200, 120))])
    events = det.check_track(1, h, now=3)
    assert any(e["type"] == "wrong_way" for e in events)


def test_correct_direction_no_event():
    det = EventDetector(expected_direction=(0, 1))
    h = history([(0, (200, 100)), (1, (200, 200)), (3, (200, 320))])
    assert det.check_track(1, h, now=3) == []


def test_illegal_parking_detected():
    det = EventDetector(no_parking_zones=[ZONE], stopped_seconds=10)
    pts = [(t, (50, 40)) for t in range(0, 16, 2)]
    events = det.check_track(7, history(pts), now=14)
    assert any(e["type"] == "illegal_parking" for e in events)


def test_moving_vehicle_in_zone_no_event():
    det = EventDetector(no_parking_zones=[ZONE], stopped_seconds=10)
    pts = [(t, (5 + t * 6, 40)) for t in range(0, 16, 2)]
    assert det.check_track(8, history(pts), now=14) == []


def test_congestion_fires_and_levels():
    det = EventDetector(congestion_threshold=5)
    assert det.check_congestion(6, now=1000)
    assert det.check_congestion(6, now=1030) == []  # cooldown
    assert EventDetector.congestion_level(12, 12) == "heavy"
    assert EventDetector.congestion_level(6, 12) == "moderate"
    assert EventDetector.congestion_level(1, 12) == "low"
