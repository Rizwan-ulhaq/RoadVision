import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.plates import (PlateVoter, clean_plate_text,
                                normalise_digits, rectify_plate)


def test_clean_plate_text():
    assert clean_plate_text(" abc-123 ") == "ABC123"
    assert clean_plate_text("LEA 22 456") == "LEA22456"
    assert clean_plate_text("") == ""
    assert clean_plate_text(None) == ""


def test_normalise_digits():
    assert normalise_digits("OISBZ") == "01582"


def test_voting_picks_consensus():
    v = PlateVoter()
    v.add(1, "ABC123", 0.9); v.add(1, "ABC123", 0.85); v.add(1, "ABC128", 0.5)
    r = v.result(1)
    assert r["plate"] == "ABC123" and r["votes"] == 2 and not r["uncertain"]


def test_low_confidence_marked_uncertain():
    v = PlateVoter()
    v.add(2, "XYZ9", 0.4); v.add(2, "XYZ9", 0.45)
    assert v.result(2)["uncertain"] is True


def test_single_read_uncertain():
    v = PlateVoter()
    v.add(3, "AAA111", 0.95)
    assert v.result(3)["uncertain"] is True  # needs min_votes


def test_rectify_plate_shape():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    out = rectify_plate(img, [[10, 10], [110, 10], [110, 50], [10, 50]])
    assert out.shape == (80, 240, 3)
