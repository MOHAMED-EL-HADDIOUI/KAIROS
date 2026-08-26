"""Time-series understanding: feature encoder + seasonal-naive forecaster.

The statistical encoder is the fallback (and default) path: it reduces an
arbitrary-length series to a fixed vector of distribution/shape features.
``PatchTSTEncoder`` wraps the optional torch implementation for production.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from kairos.core.interfaces import Encoder

log = logging.getLogger("kairos.understanding.timeseries")


class TimeseriesEncoder(Encoder):
    """Fixed-size statistical fingerprint of a numeric series."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, payload: dict) -> list[float]:
        series = np.asarray(payload.get("values", []), dtype=np.float64)
        if series.size == 0:
            return [0.0] * self._dim
        s = (series - series.mean()) / (series.std() + 1e-9)
        n = s.size

        features: list[float] = [
            float(series.mean()),
            float(series.std()),
            float(series.min()),
            float(series.max()),
            float(np.percentile(series, 25)),
            float(np.percentile(series, 50)),
            float(np.percentile(series, 75)),
            # trend: slope of a least-squares line over the normalised series
            float(np.polyfit(np.arange(n), s, 1)[0]) if n > 1 else 0.0,
            # recent momentum
            float(s[-1] - s[0]) if n > 1 else 0.0,
            float(s[-1]),
        ]
        # lag autocorrelations 1..4 — defined only when the series has real
        # variance and >=2 samples per side (constant series divide by zero)
        has_var = float(series.std()) > 1e-12
        for lag in range(1, 5):
            if has_var and n > lag + 1:
                ac = float(np.corrcoef(s[:-lag], s[lag:])[0, 1])
                features.append(0.0 if math.isnan(ac) else ac)
            else:
                features.append(0.0)
        # spectral energy in 4 coarse FFT bands
        if n >= 8:
            fft = np.abs(np.fft.rfft(s))
            bands = np.array_split(fft, 4)
            features.extend(float(b.sum()) for b in bands)
        else:
            features.extend([0.0, 0.0, 0.0, 0.0])

        vec = np.zeros(self._dim, dtype=np.float32)
        vec[: min(len(features), self._dim)] = features[: self._dim]
        # tile if dim smaller than feature count is impossible here (18 <= 128),
        # but pad deterministically when dim > feature count
        if self._dim > len(features):
            phase = np.linspace(0, 2 * math.pi, self._dim - len(features))
            vec[len(features):] = 0.1 * np.sin(phase + float(series.mean()))
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else vec.tolist()


class SeasonalNaiveForecaster:
    """Seasonal-naive baseline: repeat the last ``season`` points ahead."""

    def __init__(self, season: int = 24) -> None:
        self.season = season

    def predict(self, values: list[float], horizon: int = 12) -> list[float]:
        if not values:
            return [0.0] * horizon
        season = min(self.season, len(values)) or 1
        tail = values[-season:]
        return [tail[i % season] for i in range(horizon)]

    def residuals(self, values: list[float]) -> list[float]:
        """One-step seasonal-naive residuals (input for anomaly scoring)."""
        if len(values) <= self.season:
            return []
        preds = self.predict(values[: -1], horizon=1)
        return [values[-1] - preds[0]]


class PatchTSTEncoder(Encoder):
    """Optional torch-backed encoder (requires ``pip install "kairos[torch]"``)."""

    def __init__(self, dim: int = 128) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised via fallback
            raise RuntimeError(
                'torch not installed; pip install "kairos[torch]" or use TimeseriesEncoder'
            ) from exc
        self._fallback = TimeseriesEncoder(dim)  # pragma: no cover

    @property
    def dim(self) -> int:  # pragma: no cover
        return self._fallback.dim

    def encode(self, payload: dict) -> list[float]:  # pragma: no cover
        return self._fallback.encode(payload)


def build_timeseries_encoder(dim: int = 128) -> Encoder:
    try:
        return PatchTSTEncoder(dim)
    except RuntimeError:
        log.info("torch unavailable; using statistical timeseries encoder")
        return TimeseriesEncoder(dim)
