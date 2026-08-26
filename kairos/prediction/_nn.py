"""Small numpy neural-net primitives shared by the prediction layer.

The prediction engine favours numpy so it runs anywhere (no GPU, no torch
required); these helpers are deliberately minimal — a feed-forward MLP with
Adam — and fully deterministic given a seed. Implementation detail, not
public API.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["MLP"]


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _drelu(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(x.dtype)


def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def _dtanh(x: np.ndarray) -> np.ndarray:
    return 1.0 - np.tanh(x) ** 2


def _identity(x: np.ndarray) -> np.ndarray:
    return x


def _didentity(x: np.ndarray) -> np.ndarray:
    return np.ones_like(x)


ACTIVATIONS = {
    "relu": (_relu, _drelu),
    "tanh": (_tanh, _dtanh),
    "identity": (_identity, _didentity),
}


class MLP:
    """Feed-forward MLP with an identity output layer, trained with Adam.

    ``fit`` minimises mean-squared error with full-batch or mini-batch
    gradient descent; every source of randomness (init, shuffling) is seeded,
    so identical inputs give identical weights.
    """

    def __init__(self, sizes: Sequence[int], activation: str = "relu", seed: int = 0) -> None:
        if len(sizes) < 2:
            raise ValueError("sizes needs at least an input and an output dimension")
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation: {activation!r}")
        self.sizes = list(sizes)
        self._act, self._dact = ACTIVATIONS[activation]
        rng = np.random.default_rng(seed)
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for i in range(len(sizes) - 1):
            scale = float(np.sqrt(2.0 / sizes[i]))
            self.W.append(rng.normal(0.0, scale, size=(sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))
        self._shuffle_seed = seed + 1_000_003

    # -- forward ----------------------------------------------------------- #
    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        acts = [X]
        zs: list[np.ndarray] = []
        a = X
        for i in range(len(self.W)):
            z = a @ self.W[i] + self.b[i]
            zs.append(z)
            a = z if i == len(self.W) - 1 else self._act(z)
            acts.append(a)
        return acts, zs

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        acts, _ = self._forward(X)
        return acts[-1]

    # -- training ------------------------------------------------------------ #
    def fit(
        self,
        X,
        Y,
        epochs: int = 100,
        lr: float = 0.01,
        batch: int | None = None,
    ) -> list[float]:
        """Train on (X, Y); returns the per-epoch mean-squared-error history."""
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if Y.ndim == 1:
            Y = Y[None, :]
        if len(X) != len(Y):
            raise ValueError("X and Y must have the same number of rows")
        n = len(X)
        batch = batch or n
        rng = np.random.default_rng(self._shuffle_seed)

        mW = [np.zeros_like(w) for w in self.W]
        vW = [np.zeros_like(w) for w in self.W]
        mb = [np.zeros_like(bi) for bi in self.b]
        vb = [np.zeros_like(bi) for bi in self.b]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = 0

        losses: list[float] = []
        for _ in range(epochs):
            perm = rng.permutation(n)
            total = 0.0
            for start in range(0, n, batch):
                idx = perm[start : start + batch]
                xb, yb = X[idx], Y[idx]
                acts, zs = self._forward(xb)
                diff = acts[-1] - yb
                total += float(np.mean(diff**2)) * len(idx)
                g = 2.0 * diff / (xb.shape[0] * acts[-1].shape[1])
                for i in range(len(self.W) - 1, -1, -1):
                    gw = acts[i].T @ g
                    gb = g.sum(axis=0)
                    if i > 0:
                        g = (g @ self.W[i].T) * self._dact(zs[i - 1])
                    t += 1
                    for param, grad, m, v in (
                        (self.W[i], gw, mW[i], vW[i]),
                        (self.b[i], gb, mb[i], vb[i]),
                    ):
                        m[...] = beta1 * m + (1.0 - beta1) * grad
                        v[...] = beta2 * v + (1.0 - beta2) * grad * grad
                        mhat = m / (1.0 - beta1**t)
                        vhat = v / (1.0 - beta2**t)
                        param -= lr * mhat / (np.sqrt(vhat) + eps)
            losses.append(total / n)
        return losses
