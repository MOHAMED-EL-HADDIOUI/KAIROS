"""Time-series forecasting: Holt linear trend, seasonal naive, N-BEATS-lite.

``Forecaster`` picks a method by history length: with enough data it trains a
tiny direct multi-step MLP in numpy (N-BEATS-lite — one block on first
differences, no stacks); with less it falls back to Holt's damped linear
trend, then to a constant.
Prediction intervals come from in-sample residual spread and widen with the
step horizon.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from kairos.config import get_settings
from kairos.prediction._nn import MLP

__all__ = ["Forecaster", "NBEATSLite", "holt", "seasonal_naive"]


def seasonal_naive(history: Sequence[float], horizon: int, season: int | None = None) -> list[float]:
    """Repeat the last ``season`` observations (or just the last value)."""
    h = [float(x) for x in history]
    if not h:
        return [0.0] * horizon
    if season is None or season < 1:
        return [h[-1]] * horizon
    tail = h[-season:]
    return [tail[i % len(tail)] for i in range(horizon)]


def holt(
    history: Sequence[float],
    horizon: int,
    alpha: float = 0.4,
    beta: float = 0.2,
    damping: float = 0.9,
) -> list[float]:
    """Holt's double exponential smoothing with a damped trend."""
    h = [float(x) for x in history]
    if not h:
        return [0.0] * horizon
    if len(h) == 1:
        return [h[0]] * horizon
    level, trend = h[0], h[1] - h[0]
    for x in h[1:]:
        prev = level
        level = alpha * x + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1.0 - beta) * trend
    out: list[float] = []
    phi = 0.0
    for _ in range(horizon):
        phi = damping * (phi + 1.0)  # sum of damping^1..k
        out.append(level + phi * trend)
    return out


class NBEATSLite:
    """Direct multi-step MLP forecaster (numpy) on first differences.

    Maps the last ``lookback`` step-to-step changes straight onto the next
    ``horizon`` changes — one generic block instead of N-BEATS' trend/
    seasonality stacks; differencing plays the role of the trend stack, so
    non-stationary series (drifts, ramps) extrapolate instead of reverting
    to the training mean. Residual spread is measured on the reconstructed
    *levels*, which is also where the prediction intervals live.
    """

    def __init__(
        self,
        lookback: int = 24,
        horizon: int = 24,
        hidden: int = 32,
        seed: int = 0,
        epochs: int = 200,
    ) -> None:
        if lookback < 2 or horizon < 1:
            raise ValueError("lookback must be >= 2 and horizon >= 1")
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self._hidden = int(hidden)
        self._seed = int(seed)
        self._epochs = int(epochs)
        self._net: MLP | None = None
        self._mean = 0.0
        self._std = 1.0
        self._tail_d: np.ndarray | None = None
        self._last = 0.0
        self.sigma_steps: np.ndarray | None = None

    def min_history(self) -> int:
        return self.lookback + self.horizon + 1

    def fit(self, history: Sequence[float]) -> NBEATSLite:
        h = np.asarray(history, dtype=np.float64).ravel()
        need = self.min_history()
        if len(h) < need:
            raise ValueError(f"need at least {need} points, got {len(h)}")
        d = np.diff(h)
        self._mean = float(d.mean())
        std = float(d.std())
        self._std = std if std > 1e-9 else 1.0
        z = (d - self._mean) / self._std
        n_win = len(z) - self.lookback - self.horizon + 1
        X = np.stack([z[i : i + self.lookback] for i in range(n_win)])
        Y = np.stack(
            [z[i + self.lookback : i + self.lookback + self.horizon] for i in range(n_win)]
        )
        self._net = MLP([self.lookback, self._hidden, self.horizon], "relu", seed=self._seed)
        epochs = min(self._epochs, max(60, 8 * n_win))
        self._net.fit(X, Y, epochs=epochs, lr=0.01)
        # residual spread on reconstructed levels, per horizon step
        starts = np.arange(n_win) + self.lookback
        diffs_pred = self._net.predict(X) * self._std + self._mean
        levels_pred = h[starts][:, None] + np.cumsum(diffs_pred, axis=1)
        levels_true = np.stack([h[s + 1 : s + 1 + self.horizon] for s in starts])
        sigma = (levels_true - levels_pred).std(axis=0)
        self.sigma_steps = np.maximum(sigma, 1e-3)
        self._tail_d = z[-self.lookback :].copy()
        self._last = float(h[-1])
        return self

    def predict(self) -> list[float]:
        if self._net is None or self._tail_d is None:
            raise RuntimeError("NBEATSLite.predict() called before fit()")
        diffs = self._net.predict(self._tail_d)[0] * self._std + self._mean
        points = self._last + np.cumsum(diffs)
        return [float(v) for v in points]


class Forecaster:
    """Method-selecting forecaster with prediction intervals."""

    def __init__(
        self,
        horizon: int | None = None,
        lookback: int | None = None,
        hidden: int = 32,
        seed: int | None = None,
    ) -> None:
        settings = get_settings()
        self.horizon = int(horizon if horizon is not None else settings.forecast_horizon)
        self.lookback = int(lookback if lookback is not None else self.horizon)
        self._hidden = int(hidden)
        self.seed = int(settings.seed if seed is None else seed)

    def forecast(
        self,
        history: Sequence[float],
        horizon: int | None = None,
        method: str = "auto",
        season: int | None = None,
    ) -> dict:
        """Forecast the next ``horizon`` points of ``history``.

        Returns ``{"method", "horizon", "points", "lower", "upper"}`` with
        ~95% intervals. ``method`` is one of nbeats / holt / seasonal_naive /
        constant ("auto" selects by history length).
        """
        h = [float(x) for x in history]
        horizon = int(horizon if horizon is not None else self.horizon)
        if horizon < 1:
            raise ValueError("horizon must be >= 1")

        sigma_steps: np.ndarray | None = None
        if not h:
            chosen, points = "constant", [0.0] * horizon
        elif method == "seasonal_naive":
            chosen, points = "seasonal_naive", seasonal_naive(h, horizon, season)
        elif method == "constant":
            chosen, points = "constant", [h[-1]] * horizon
        elif method == "holt":
            chosen, points = "holt", holt(h, horizon)
        elif method == "nbeats":
            chosen, points, sigma_steps = self._nbeats(h, horizon)
        elif method == "auto":
            if len(h) >= self.lookback + horizon + 1:
                chosen, points, sigma_steps = self._nbeats(h, horizon)
            elif len(h) >= 2:
                chosen, points = "holt", holt(h, horizon)
            else:
                chosen, points = "constant", [h[-1]] * horizon
        else:
            raise ValueError(f"unknown forecast method: {method!r}")

        if sigma_steps is None:
            base = float(np.std(h)) if len(h) >= 2 else (abs(h[-1]) * 0.1 if h else 1.0)
            base = max(base, 1e-6)
            sigma_steps = np.full(horizon, base)
        widen = np.sqrt(np.arange(1, horizon + 1))
        half = 1.96 * sigma_steps * widen
        pts = np.asarray(points, dtype=np.float64)
        return {
            "method": chosen,
            "horizon": horizon,
            "points": [round(float(p), 6) for p in pts],
            "lower": [round(float(p - w), 6) for p, w in zip(pts, half, strict=True)],
            "upper": [round(float(p + w), 6) for p, w in zip(pts, half, strict=True)],
        }

    def _nbeats(self, h: list[float], horizon: int) -> tuple[str, list[float], np.ndarray | None]:
        lookback = min(self.lookback, max(2, len(h) - horizon - 1))
        model = NBEATSLite(
            lookback=lookback,
            horizon=horizon,
            hidden=self._hidden,
            seed=self.seed,
        )
        try:
            model.fit(h)
        except ValueError:
            points = holt(h, horizon)
            return "holt", points, None
        return "nbeats", model.predict(), model.sigma_steps
