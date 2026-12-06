"""LSTM traffic-flow forecasting.

Trains on a univariate flow series (vehicles per interval), evaluates on
a held-out chronological tail with MAE and RMSE, and compares against a
persistence baseline (last value repeated).
"""
from __future__ import annotations
import math
import numpy as np


def make_windows(series, window=12):
    """Sliding windows: X[i] = series[i:i+window], y[i] = series[i+window]."""
    series = np.asarray(series, dtype=np.float32)
    if len(series) <= window:
        return np.empty((0, window, 1), dtype=np.float32), np.empty((0,), dtype=np.float32)
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i + window])
        y.append(series[i + window])
    return np.array(X, dtype=np.float32)[..., None], np.array(y, dtype=np.float32)


def mae(actual, predicted):
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.mean(np.abs(a - p))) if len(a) else 0.0


def rmse(actual, predicted):
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((a - p) ** 2))) if len(a) else 0.0


class FlowForecaster:
    def __init__(self, window=12, hidden=32, epochs=60, lr=0.01, seed=42):
        self.window, self.hidden, self.epochs, self.lr, self.seed = window, hidden, epochs, lr, seed
        self.scale = 1.0
        self.model = None

    def _build(self):
        import torch
        torch.manual_seed(self.seed)

        class Net(torch.nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.lstm = torch.nn.LSTM(1, hidden, batch_first=True)
                self.head = torch.nn.Linear(hidden, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :]).squeeze(-1)

        return Net(self.hidden)

    def fit_evaluate(self, series, test_fraction=0.2):
        """Train on the first part, evaluate on the held-out tail.
        Returns metrics dict including a persistence baseline."""
        import torch
        series = np.asarray(series, dtype=np.float32)
        self.scale = float(series.max()) if series.max() > 0 else 1.0
        scaled = series / self.scale
        X, y = make_windows(scaled, self.window)
        split = int(len(X) * (1 - test_fraction))
        Xtr, ytr, Xte, yte = X[:split], y[:split], X[split:], y[split:]
        self.model = self._build()
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
        for _ in range(self.epochs):
            self.model.train()
            opt.zero_grad()
            loss = loss_fn(self.model(xt), yt)
            loss.backward()
            opt.step()
        self.model.eval()
        with torch.no_grad():
            pred = self.model(torch.tensor(Xte)).numpy() * self.scale
        actual = yte * self.scale
        persistence = Xte[:, -1, 0] * self.scale
        return {"mae": round(mae(actual, pred), 3),
                "rmse": round(rmse(actual, pred), 3),
                "baseline_mae": round(mae(actual, persistence), 3),
                "baseline_rmse": round(rmse(actual, persistence), 3),
                "train_windows": int(len(Xtr)), "test_windows": int(len(Xte)),
                "actual": [float(v) for v in actual],
                "predicted": [float(v) for v in pred]}

    def predict_next(self, recent):
        import torch
        if self.model is None:
            raise RuntimeError("Model has not been trained.")
        x = np.asarray(recent[-self.window:], dtype=np.float32) / self.scale
        with torch.no_grad():
            out = self.model(torch.tensor(x[None, :, None]))
        return float(out.item() * self.scale)

    def save(self, path):
        import torch
        torch.save({"state": self.model.state_dict(), "scale": self.scale,
                    "window": self.window, "hidden": self.hidden}, path)
