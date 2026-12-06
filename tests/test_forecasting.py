import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parktraffic.forecasting import FlowForecaster, mae, make_windows, rmse


def test_make_windows():
    X, y = make_windows(np.arange(20, dtype=np.float32), window=5)
    assert X.shape == (15, 5, 1) and y.shape == (15,)
    assert y[0] == 5


def test_metrics():
    assert mae([1, 2, 3], [1, 2, 3]) == 0.0
    assert rmse([0, 0], [3, 4]) == 3.5355339059327378 or abs(rmse([0, 0], [3, 4]) - 3.5355) < 1e-3


def test_forecaster_trains_and_predicts():
    rng = np.random.default_rng(0)
    series = (50 + 20 * np.sin(np.linspace(0, 12, 200)) + rng.normal(0, 2, 200)).astype(np.float32)
    f = FlowForecaster(window=12, epochs=15)
    m = f.fit_evaluate(series)
    assert m["test_windows"] > 0
    assert m["mae"] >= 0 and m["rmse"] >= m["mae"] * 0.5
    nxt = f.predict_next(series[-12:])
    assert np.isfinite(nxt)
