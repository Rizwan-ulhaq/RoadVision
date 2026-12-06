import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from parktraffic.app import create_app
from parktraffic.storage import Store


def make_client(tmp_path):
    db = tmp_path / "test.db"
    store = Store(str(db))
    store.add_count(1000.0, "car", "inbound", 3)
    store.add_plate(1, "ABC123", 0.92, False, 1000.0)
    store.add_event(1000.0, "congestion", "medium", None, "busy")
    store.add_flow(1000.0, 5)
    store.close()
    return TestClient(create_app(db_path=str(db)))


def test_index_and_static(tmp_path):
    c = make_client(tmp_path)
    assert c.get("/").status_code == 200
    assert "Parking" in c.get("/").text
    assert c.get("/static/css/style.css").status_code == 200
    assert c.get("/static/js/app.js").status_code == 200


def test_overview(tmp_path):
    o = make_client(tmp_path).get("/api/overview").json()
    assert o["vehicles_counted"] == 3
    assert o["total_slots"] == 4
    assert o["congestion_level"] in ("low", "moderate", "heavy")


def test_plates_search_and_export(tmp_path):
    c = make_client(tmp_path)
    rows = c.get("/api/plates?q=ABC").json()
    assert rows and rows[0]["plate"] == "ABC123"
    assert c.get("/api/plates?q=ZZZ").json() == []
    csv_text = c.get("/api/export/plates.csv").text
    assert "ABC123" in csv_text


def test_slots_counts_events_forecast(tmp_path):
    c = make_client(tmp_path)
    slots = c.get("/api/slots").json()
    assert len(slots) == 4 and all(not s["occupied"] for s in slots)
    assert c.get("/api/counts?class_name=car").json()[0]["n"] == 3
    assert c.get("/api/counts?class_name=bus").json() == []
    assert c.get("/api/events?severity=medium").json()
    assert c.get("/api/events?severity=high").json() == []
    f = c.get("/api/forecast").json()
    assert "mae" in f or "message" in f


def test_intersection_and_signs_endpoints(tmp_path):
    c = make_client(tmp_path)
    d = c.get("/api/intersection").json()
    assert "queues" in d and "violations" in d and "control" in d["note"] or "does not control" in d["note"]
    assert c.get("/api/signs").json() == []
    assert c.get("/api/export/signs.csv").status_code == 200
