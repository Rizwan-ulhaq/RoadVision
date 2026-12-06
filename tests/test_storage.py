import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.storage import Store


def test_session_duration(tmp_path):
    s = Store(str(tmp_path / "x.db"))
    sid = s.open_session("A1", 5, "ABC123", 100.0)
    s.close_session(sid, 160.0)
    row = s.sessions()[0]
    assert row["duration_s"] == 60.0
    s.close()
