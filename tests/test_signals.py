import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.events import TrackHistory
from parktraffic.signals import (QueueCounter, RedLightMonitor,
                                 SignalStateSmoother, classify_signal_crop,
                                 recommend_green_times, JunctionSimulation)


def light_crop(colour):
    img = np.zeros((90, 30, 3), dtype=np.uint8)
    band = {"red": (0, 30), "yellow": (30, 60), "green": (60, 90)}[colour]
    bgr = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 255, 0)}[colour]
    img[band[0]:band[1], :] = bgr
    return img


def test_classify_signal_crop():
    assert classify_signal_crop(light_crop("red"))[0] == "red"
    assert classify_signal_crop(light_crop("green"))[0] == "green"
    assert classify_signal_crop(np.zeros((90, 30, 3), dtype=np.uint8))[0] == "unknown"


def test_smoother_ignores_single_flicker():
    s = SignalStateSmoother(window=5, min_agree=3)
    for _ in range(3):
        s.push("red")
    assert s.push("green") == "red"          # one flicker frame
    assert s.push("green") == "red"
    assert s.push("green") == "green"        # sustained change wins


def test_red_light_violation():
    mon = RedLightMonitor([[0, 100], [400, 100]])
    assert mon.check(1, (200, 60), "red") is None
    ev = mon.check(1, (200, 140), "red")
    assert ev and ev["type"] == "red_light_violation"
    assert mon.check(1, (200, 200), "red") is None  # once per vehicle


def test_no_violation_on_green():
    mon = RedLightMonitor([[0, 100], [400, 100]])
    mon.check(2, (200, 60), "green")
    assert mon.check(2, (200, 140), "green") is None


def test_queue_counter():
    lanes = {"north": [[0, 0], [200, 0], [200, 300], [0, 300]]}
    qc = QueueCounter(lanes)
    h = TrackHistory()
    for t in range(4):
        h.add(t, (100, 150), (100, 180))
    dets = [{"box": [80, 100, 120, 180], "track_id": 1, "class_name": "car"}]
    hist = {1: h}
    assert qc.update(dets, hist, now=3)["north"] == 1
    # moving vehicle does not count as waiting
    h2 = TrackHistory()
    for t in range(4):
        h2.add(t, (100, 40 + t * 40), (100, 70 + t * 40))
    assert qc.update(dets, {1: h2}, now=3)["north"] == 0


def test_recommend_green_times_bounds():
    g = recommend_green_times({"ns": 20, "ew": 0}, cycle=90)
    assert g["ns"] > g["ew"]
    assert all(10 <= v <= 60 for v in g.values())
    assert sum(g.values()) == 90


def test_simulation_runs_and_reports():
    sim = JunctionSimulation(duration_s=600, seed=7).compare()
    assert sim["fixed"]["mean_delay_s"] >= 0
    assert sim["adaptive"]["vehicles_served"] > 0
    assert "Simulation" in sim["note"]
