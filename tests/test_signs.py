import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.signs import GTSRB_LABELS, SignClassifier, label_for
from parktraffic.storage import Store


def test_label_mapping():
    assert len(GTSRB_LABELS) == 43
    assert label_for(14) == "Stop"
    assert label_for(19) == "Dangerous curve left"
    assert label_for(2) == "Speed limit 50"
    assert label_for(99) == "Unknown sign"


def test_classifier_inference_path():
    clf = SignClassifier()
    crop = np.zeros((60, 60, 3), dtype=np.uint8)
    crop[:, :] = (0, 0, 200)
    out = clf.predict(crop)
    assert 0 <= out["class_id"] < 43
    assert out["label"] == label_for(out["class_id"])
    assert 0.0 <= out["confidence"] <= 1.0
    assert isinstance(out["uncertain"], bool)


def test_sign_inventory_logging(tmp_path):
    s = Store(str(tmp_path / "x.db"))
    s.add_sign(100.0, "Stop", 14, 0.93, False, "camera-1")
    s.add_sign(101.0, "Yield", 13, 0.41, True, "camera-1")
    rows = s.signs()
    assert len(rows) == 2 and rows[0]["label"] == "Yield"
    assert s.signs("Stop")[0]["confidence"] == 0.93
    s.close()
