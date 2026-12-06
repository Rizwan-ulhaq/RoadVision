import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.geometry import HomographySpeed, point_in_polygon

IMG = [[0, 0], [100, 0], [100, 100], [0, 100]]
WORLD = [[0, 0], [10, 0], [10, 10], [0, 10]]  # 10 m x 10 m


def test_point_in_polygon():
    assert point_in_polygon((50, 50), IMG)
    assert not point_in_polygon((150, 50), IMG)


def test_speed_math():
    s = HomographySpeed(IMG, WORLD)
    # 5 m in 1 s -> 18 km/h
    assert abs(s.speed_kmh((50, 50), (50, 100), 1.0) - 18.0) < 0.5
    # stationary
    assert s.speed_kmh((50, 50), (50, 50), 2.0) == 0.0
    # zero dt guarded
    assert s.speed_kmh((50, 50), (50, 100), 0) == 0.0
