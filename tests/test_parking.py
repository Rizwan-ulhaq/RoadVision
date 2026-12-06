import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.config import SlotConfig
from parktraffic.parking import SlotOccupancy


def det(x, y, tid=1):
    return {"box": [x - 20, y - 40, x + 20, y], "track_id": tid, "class_name": "car"}


def test_slot_occupied_and_free():
    slots = [SlotConfig("A1", [[0, 0], [100, 0], [100, 100], [0, 100]]),
             SlotConfig("A2", [[200, 0], [300, 0], [300, 100], [200, 100]])]
    occ = SlotOccupancy(slots).evaluate([det(50, 90)])
    assert occ["A1"] == 1
    assert occ["A2"] is None
    assert SlotOccupancy.summary(occ) == {"total": 2, "occupied": 1, "free": 1}


def test_no_detections_all_free():
    slots = [SlotConfig("A1", [[0, 0], [10, 0], [10, 10], [0, 10]])]
    assert SlotOccupancy(slots).evaluate([])["A1"] is None
