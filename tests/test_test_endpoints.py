"""Tests for the live-test endpoints (/api/test/*).

The detector, sign classifier, signal classifier and OCR run for real
where they are fast enough (single images). The traffic-video test
stubs the tracker with a deterministic fake so the counting path is
exercised without a multi-minute tracking run.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient

import parktraffic.app as app_module
from parktraffic.app import create_app
from parktraffic.signs import GTSRB_LABELS

BASE = Path(__file__).resolve().parent.parent
PARKING_JPG = BASE / "data" / "parking.jpg"
GTSRB_IMG = BASE / "data" / "gtsrb" / "GTSRB" / "Final_Test" / "Images" / "00000.ppm"
PLATE_PHOTO = (BASE / "data" / "demo_cache" /
               "900_Singapore_licence_plate_1990_rear_SDN7484U.jpg")
SIGNAL_PHOTO = (BASE / "data" / "demo_cache" /
                "800_UK_Green_Traffic_Light_Signal_-_geograph.org.uk_-_5264295.jpg")


def make_client(tmp_path):
    return TestClient(create_app(db_path=str(tmp_path / "test.db")))


def post_file(client, url, path, content_type="image/jpeg"):
    return client.post(url, files={"file": (path.name, path.read_bytes(), content_type)})


def test_parking_image_real_detector(tmp_path):
    c = make_client(tmp_path)
    r = post_file(c, "/api/test/parking-image", PARKING_JPG)
    assert r.status_code == 200
    d = r.json()
    assert d["vehicles_detected"] >= 5
    assert d["image"].startswith("data:image/jpeg;base64,")
    # parking.jpg IS the configured scene, so the slot map applies
    assert d["scene_match"] is True
    assert d["slots"] is not None and len(d["slots"]) == 4
    occupied = {s["slot_id"] for s in d["slots"] if s["occupied"]}
    assert occupied == {"A1", "A2", "A4"}  # same result as the seed run


def test_parking_image_wrong_size_skips_slots(tmp_path):
    import cv2
    small = tmp_path / "small.jpg"
    img = cv2.imread(str(PARKING_JPG))
    cv2.imwrite(str(small), cv2.resize(img, (640, 427)))
    c = make_client(tmp_path)
    d = post_file(c, "/api/test/parking-image", small).json()
    assert d["scene_match"] is False
    assert d["slots"] is None
    assert "slot map applies to the configured camera view" in d["note"]


def test_traffic_image_real_detector(tmp_path):
    c = make_client(tmp_path)
    d = post_file(c, "/api/test/traffic-image", PARKING_JPG).json()
    assert d["vehicles_detected"] >= 5
    assert d["by_class"].get("car", 0) >= 1
    assert d["image"].startswith("data:image/jpeg;base64,")


def test_bad_upload_is_400(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/api/test/parking-image",
               files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_sign_image_real_classifier_and_logging(tmp_path):
    if not GTSRB_IMG.exists():
        pytest.skip("GTSRB test images not present in this checkout")
    c = make_client(tmp_path)
    before = len(c.get("/api/signs").json())
    r = post_file(c, "/api/test/sign-image", GTSRB_IMG, "image/x-portable-pixmap")
    assert r.status_code == 200
    d = r.json()
    assert d["found"] is True
    assert d["label"] in GTSRB_LABELS
    assert len(d["top3"]) == 3
    assert d["top3"][0]["label"] == d["label"]
    rows = c.get("/api/signs").json()
    assert len(rows) == before + 1
    assert rows[0]["scene"] == "Live test"


def test_signal_image_real_and_logging(tmp_path):
    if not SIGNAL_PHOTO.exists():
        pytest.skip("demo-cache signal photo not present")
    c = make_client(tmp_path)
    d = post_file(c, "/api/test/signal-image", SIGNAL_PHOTO).json()
    assert d["state"] == "green"  # the photo's true state, as in the seed run
    assert d["housing_found"] is True
    latest = c.get("/api/intersection").json()["signal"]
    assert latest is not None and latest["state"] == "green"


def test_plate_image_real_ocr_and_logging(tmp_path):
    if not PLATE_PHOTO.exists():
        pytest.skip("demo-cache plate photo not present")
    engine, _ = app_module._ocr()
    if engine is None:
        pytest.skip("no OCR engine available in this environment")
    c = make_client(tmp_path)
    d = post_file(c, "/api/test/plate-image", PLATE_PHOTO).json()
    assert d["engine"] == engine
    assert d["found"] is True
    assert "SDN7484U" in d["plate"]
    assert d["uncertain"] is False
    rows = c.get("/api/plates").json()
    assert rows and "SDN7484U" in rows[0]["plate"]


class _FakeTracker:
    """One car driving straight down the frame, one new position per call."""

    def __init__(self):
        self.calls = 0

    def track(self, frame, tracker=None, imgsz=640):
        self.calls += 1
        cy = 40 + 9 * self.calls  # crosses the scaled line (y=270 @360p) mid-clip
        return [{"box": [300.0, cy - 20.0, 340.0, cy + 20.0],
                 "class_name": "car", "confidence": 0.9, "track_id": 1}]


def test_traffic_video_counting_with_stub_tracker(tmp_path, monkeypatch):
    import cv2
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    import numpy as np
    for _ in range(40):
        writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
    writer.release()
    monkeypatch.setattr(app_module, "_tracker", lambda: _FakeTracker())
    c = make_client(tmp_path)
    r = c.post("/api/test/traffic-video",
               files={"file": ("clip.mp4", clip.read_bytes(), "video/mp4")})
    assert r.status_code == 200
    d = r.json()
    assert d["frames_processed"] == 40
    assert d["detections"] == 40
    assert d["counts"]["total"] == 1
    assert d["counts_detail"] == [
        {"class_name": "car", "direction": "inbound", "n": 1}]
    assert d["image"].startswith("data:image/jpeg;base64,")
