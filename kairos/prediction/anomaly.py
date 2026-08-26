"""Anomaly detection over rolling time series.

The default implementation is a compact dense autoencoder written in numpy:
a VAE's reconstruction-error score without the sampling. When torch is
installed and selected (``backend="torch"`` or ``KAIROS_ANOMALY_BACKEND``),
a real VAE takes its place behind the same interface.

Models are trained per key (e.g. a region metric such as
``reg:KANSAI:seismic``) on sliding windows drawn from a rolling history, so
"normal" tracks the recent regime instead of a frozen global baseline. The
score is the reconstruction error relative to the training baseline:
``score`` ~1.0 means normal, larger means surprising; ``score_norm`` maps
the excess onto [0, 1) for thresholding by the alert engine.
"""

from __future__ import annotations

import hashlib
import os
from collections import deque
from collections.abc import Sequence

import numpy as np

from kairos.config import get_settings
from kairos.prediction._nn import MLP

__all__ = ["AnomalyDetector"]


def _key_seed(key: str, base: int) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return (base + int.from_bytes(digest[:4], "big")) % (2**32)


def _sliding_windows(values: np.ndarray, window: int) -> np.ndarray:
    n = len(values) - window + 1
    return np.stack([values[i : i + window] for i in range(n)])


class _NumpyAutoencoder:
    """Standardised sliding-window autoencoder (reconstruction-error score)."""

    def __init__(self, dim: int, hidden: int, seed: int, epochs: int) -> None:
        self._net = MLP([dim, hidden, dim], activation="tanh", seed=seed)
        self._epochs = epochs
        self.mean = 0.0
        self.std = 1.0

    def fit(self, windows: np.ndarray, stats_source: np.ndarray) -> float:
        self.mean = float(stats_source.mean())
        std = float(stats_source.std())
        self.std = std if std > 1e-9 else 1.0
        X = (windows - self.mean) / self.std
        self._net.fit(X, X, epochs=self._epochs, lr=0.01)
        recon = self._net.predict(X)
        baseline = float(np.mean((recon - X) ** 2))
        return max(baseline, 1e-6)

    def error(self, window: np.ndarray) -> float:
        x = (window - self.mean) / self.std
        return float(np.mean((self._net.predict(x) - x) ** 2))


class _TorchVAE:
    """Same interface as the numpy autoencoder, backed by a small VAE.

    Scoring uses the encoder mean (no sampling), so scores are deterministic
    once the model is fitted.
    """

    def __init__(self, dim: int, hidden: int, seed: int, epochs: int,
                 latent: int = 8, beta: float = 0.05, lr: float = 0.01) -> None:
        try:
            import torch
            from torch import nn
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                'torch backend requested but torch is not installed; '
                'pip install "kairos[torch]"'
            ) from exc
        self._torch = torch
        torch.manual_seed(seed)
        self._epochs = epochs
        self._beta = beta
        self._lr = lr
        self.mean = 0.0
        self.std = 1.0
        self._enc = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh())
        self._mu = nn.Linear(hidden, latent)
        self._logvar = nn.Linear(hidden, latent)
        self._dec = nn.Sequential(nn.Linear(latent, hidden), nn.Tanh(), nn.Linear(hidden, dim))

    def _recon(self, x):
        h = self._enc(x)
        mu, logvar = self._mu(h), self._logvar(h)
        return self._dec(mu), mu, logvar

    def fit(self, windows: np.ndarray, stats_source: np.ndarray) -> float:
        torch = self._torch
        self.mean = float(stats_source.mean())
        std = float(stats_source.std())
        self.std = std if std > 1e-9 else 1.0
        X = torch.tensor((windows - self.mean) / self.std, dtype=torch.float32)
        params = (
            list(self._enc.parameters())
            + list(self._mu.parameters())
            + list(self._logvar.parameters())
            + list(self._dec.parameters())
        )
        opt = torch.optim.Adam(params, lr=self._lr)
        for _ in range(self._epochs):
            opt.zero_grad()
            recon, mu, logvar = self._recon(X)
            mse = torch.mean((recon - X) ** 2)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = mse + self._beta * kl
            loss.backward()
            opt.step()
        with torch.no_grad():
            recon, _, _ = self._recon(X)
            baseline = float(torch.mean((recon - X) ** 2))
        return max(baseline, 1e-6)

    def error(self, window: np.ndarray) -> float:
        torch = self._torch
        x = torch.tensor(
            ((window - self.mean) / self.std)[None, :], dtype=torch.float32
        )
        with torch.no_grad():
            recon, _, _ = self._recon(x)
            return float(torch.mean((recon - x) ** 2))


class AnomalyDetector:
    """Rolling-window anomaly scoring keyed by series (e.g. per region)."""

    def __init__(
        self,
        window: int | None = None,
        backend: str | None = None,
        hidden: int = 16,
        epochs: int = 150,
        seed: int | None = None,
        history_factor: int = 4,
        min_samples: int = 8,
        refit_every: int | None = None,
    ) -> None:
        settings = get_settings()
        self.window = int(window if window is not None else settings.anomaly_window)
        if self.window < 4:
            raise ValueError("window must be at least 4")
        self.seed = int(settings.seed if seed is None else seed)
        if backend is None:
            backend = os.environ.get("KAIROS_ANOMALY_BACKEND", "auto")
        self.backend = self._resolve_backend(backend)
        self._hidden = int(hidden)
        self._epochs = int(epochs)
        self._min_samples = int(min_samples)
        self._refit_every = int(refit_every if refit_every is not None else self.window)
        cap = self.window * max(2, int(history_factor))
        self._cap = cap
        self._history: dict[str, deque[float]] = {}
        self._models: dict[str, object] = {}
        self._baseline: dict[str, float] = {}
        self._since_fit: dict[str, int] = {}

    @staticmethod
    def _resolve_backend(backend: str) -> str:
        if backend == "numpy":
            return "numpy"
        if backend in ("torch", "auto"):
            try:
                import torch  # noqa: F401
            except ImportError:
                if backend == "torch":
                    raise RuntimeError(
                        'torch backend requested but torch is not installed; '
                        'pip install "kairos[torch]"'
                    ) from None
                return "numpy"
            return "torch"
        raise ValueError(f"unknown anomaly backend: {backend!r}")

    # -- model lifecycle ------------------------------------------------------ #
    def _make_model(self, key: str):
        model_seed = _key_seed(key, self.seed)
        if self.backend == "torch":
            return _TorchVAE(self.window, self._hidden, model_seed, self._epochs)
        return _NumpyAutoencoder(self.window, self._hidden, model_seed, self._epochs)

    def _fit(self, key: str) -> None:
        hist = np.asarray(self._history[key], dtype=np.float64)
        windows = _sliding_windows(hist, self.window)
        model = self._make_model(key)
        baseline = model.fit(windows, hist)
        self._models[key] = model
        self._baseline[key] = baseline
        self._since_fit[key] = 0

    def fitted(self, key: str) -> bool:
        return key in self._models

    # -- observation + scoring ------------------------------------------------- #
    def observe(self, key: str, value: float, ts: float | None = None) -> dict:
        """Append ``value`` to the key's series and return the current score."""
        value = float(value)
        hist = self._history.get(key)
        if hist is None:
            hist = deque(maxlen=self._cap)
            self._history[key] = hist
        hist.append(value)

        if key not in self._models:
            if len(hist) >= self.window + self._min_samples:
                self._fit(key)
        else:
            self._since_fit[key] += 1
            if self._since_fit[key] >= self._refit_every:
                self._fit(key)
        return self.score(key, observed=value)

    def score(self, key: str, observed: float | None = None) -> dict:
        """Latest anomaly score for ``key`` (no new observation recorded)."""
        hist = self._history.get(key)
        model = self._models.get(key)
        if model is None or hist is None or len(hist) < self.window:
            return {
                "key": key, "fitted": False, "score": 0.0, "score_norm": 0.0,
                "observed": observed, "mean": None, "std": None, "samples": len(hist or ()),
            }
        window = np.asarray(list(hist)[-self.window:], dtype=np.float64)
        err = model.error(window)
        ratio = err / self._baseline[key]
        excess = max(ratio - 1.0, 0.0)
        return {
            "key": key,
            "fitted": True,
            "score": round(ratio, 4),
            "score_norm": round(excess / (1.0 + excess), 4),
            "observed": observed,
            "mean": round(float(window.mean()), 6),
            "std": round(float(window.std()), 6),
            "samples": len(hist),
        }

    def scores(self) -> list[dict]:
        """Current score for every key that has at least one observation."""
        return [self.score(key) for key in sorted(self._history)]


def feed(detector: AnomalyDetector, key: str, values: Sequence[float]) -> dict:
    """Convenience: push a whole series through ``observe``; returns last score."""
    result: dict = {}
    for v in values:
        result = detector.observe(key, v)
    return result
