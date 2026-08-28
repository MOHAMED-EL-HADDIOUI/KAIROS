"""Dispatch policies for the meta-agent: which specialists handle an event batch.

Policies map a context feature vector (built from the events themselves) to a
ranked subset of specialist names. Four implementations share one interface:

- :class:`HeuristicPolicy` — rank by per-domain keyword/severity affinity.
- :class:`BanditPolicy` — context-free epsilon-greedy bandit.
- :class:`ContextualPolicy` — linear reward-weighted (softmax scores).
- :class:`~kairos.rl.ppo.PPOPolicy` — per-domain Bernoulli policy trained with
  a clipped surrogate objective (numpy PPO-lite).

All are JSON-checkpointable (``save_policy`` / ``load_policy``); the
meta-agent falls back to the heuristic when no checkpoint exists, so a fresh
checkout works out of the box.
"""

from __future__ import annotations

import json
import os
from abc import ABC

import numpy as np

from kairos.core.events import Event

__all__ = [
    "ACTIONS",
    "BanditPolicy",
    "ContextualPolicy",
    "DOMAIN_KEYWORDS",
    "DispatchPolicy",
    "HeuristicPolicy",
    "context_features",
    "load_policy",
    "n_features",
    "save_policy",
]

ACTIONS = ["climate", "economic", "geopolitical", "health"]  # sorted, stable order

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "climate": (
        "earthquake", "typhoon", "flood", "drought", "wildfire", "heatwave",
        "storm", "tsunami", "cyclone", "eruption", "landslide",
    ),
    "economic": (
        "shortage", "inflation", "default", "recession", "supply chain",
        "export controls", "currency", "trade", "commodity", "chip",
        "port closure", "shipping",
    ),
    "geopolitical": (
        "sanctions", "conflict", "war", "coup", "military", "border",
        "treaty", "escalation", "blockade", "mobilization", "tension",
    ),
    "health": (
        "outbreak", "epidemic", "pandemic", "virus", "infection", "vaccine",
        "hospital", "disease", "quarantine", "pathogen",
    ),
}

_N_GLOBAL = 2  # global features: mean severity + event volume


def n_features(actions: list[str] | None = None) -> int:
    return len(actions or ACTIONS) + _N_GLOBAL


def _event_fields(e) -> tuple[str, float]:
    """(blob, severity) for an Event model or a plain dict."""
    if isinstance(e, Event):
        blob = f"{e.title} {e.text or ''}".lower()
        sev = float(e.severity)
    else:
        blob = f"{e.get('title', '')} {e.get('text', '')}".lower()
        sev = float(e.get("severity", 0.5) or 0.5)
    return blob, sev


def context_features(events, actions: list[str] | None = None) -> np.ndarray:
    """Feature vector: per-domain affinity scores + 2 global signals.

    Per-domain affinity blends the max severity of matching events with
    keyword-hit volume; global features are mean severity and (capped) count.
    """
    actions = actions or ACTIONS
    feats = np.zeros(len(actions) + _N_GLOBAL)
    if not events:
        return feats
    sevs: list[float] = []
    for e in events:
        blob, sev = _event_fields(e)
        sevs.append(sev)
        for i, domain in enumerate(actions):
            hits = sum(blob.count(kw) for kw in DOMAIN_KEYWORDS.get(domain, ()))
            if hits:
                feats[i] = max(feats[i], min(1.0, 0.6 * sev + 0.05 * hits))
    feats[len(actions)] = float(np.mean(sevs))
    feats[len(actions) + 1] = min(len(events) / 10.0, 1.0)
    return feats


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
class DispatchPolicy(ABC):
    """Common interface consumed by the meta-agent."""

    actions: list[str]

    def choose(self, features: np.ndarray, k: int = 2) -> list[str]:  # pragma: no cover
        raise NotImplementedError

    def update(self, features: np.ndarray, chosen: list[str], reward: float) -> None:  # noqa: B027
        """Optional learning hook (no-op for frozen policies)."""

    def to_dict(self) -> dict:  # pragma: no cover
        raise NotImplementedError


class HeuristicPolicy(DispatchPolicy):
    """Rank specialists by their context-feature affinity. Always available."""

    def __init__(self, actions: list[str] | None = None) -> None:
        self.actions = list(actions or ACTIONS)

    def choose(self, features: np.ndarray, k: int = 2) -> list[str]:
        n = len(self.actions)
        k = max(1, min(int(k), n))
        order = sorted(range(n), key=lambda i: (-float(features[i]), i))
        picks = [i for i in order if float(features[i]) > 0.0][:k]
        if not picks:
            picks = [order[0]]
        return [self.actions[i] for i in picks]

    def to_dict(self) -> dict:
        return {"type": "heuristic", "actions": self.actions}


class BanditPolicy(DispatchPolicy):
    """Context-free epsilon-greedy bandit over specialist names."""

    def __init__(
        self,
        actions: list[str] | None = None,
        epsilon: float = 0.15,
        seed: int = 0,
        values: list[float] | None = None,
        counts: list[int] | None = None,
    ) -> None:
        self.actions = list(actions or ACTIONS)
        self.epsilon = float(epsilon)
        self.values = np.asarray(values, dtype=np.float64) if values is not None \
            else np.zeros(len(self.actions))
        self.counts = np.asarray(counts, dtype=np.int64) if counts is not None \
            else np.zeros(len(self.actions), dtype=np.int64)
        self._rng = np.random.default_rng(seed)
        self._seed = seed

    def choose(self, features: np.ndarray, k: int = 2) -> list[str]:
        n = len(self.actions)
        k = max(1, min(int(k), n))
        order = sorted(range(n), key=lambda i: (-float(self.values[i]), i))
        picks = order[:k]
        if self._rng.random() < self.epsilon:
            rest = [i for i in range(n) if i not in picks]
            if rest:
                picks[-1] = int(self._rng.choice(rest))
        return [self.actions[i] for i in picks]

    def update(self, features: np.ndarray, chosen: list[str], reward: float) -> None:
        if not chosen:
            return
        credit = float(reward) / len(chosen)
        for name in chosen:
            if name not in self.actions:
                continue
            i = self.actions.index(name)
            self.counts[i] += 1
            self.values[i] += (credit - self.values[i]) / self.counts[i]

    def to_dict(self) -> dict:
        return {
            "type": "bandit",
            "actions": self.actions,
            "epsilon": self.epsilon,
            "seed": self._seed,
            "values": [round(float(v), 6) for v in self.values],
            "counts": [int(c) for c in self.counts],
        }


class ContextualPolicy(DispatchPolicy):
    """Linear action scores with reward-weighted updates."""

    def __init__(
        self,
        actions: list[str] | None = None,
        n_feat: int | None = None,
        lr: float = 0.1,
        epsilon: float = 0.1,
        seed: int = 0,
        weights: list[list[float]] | None = None,
    ) -> None:
        self.actions = list(actions or ACTIONS)
        self._n = n_feat or n_features(self.actions)
        self.lr = float(lr)
        self.epsilon = float(epsilon)
        self.W = (
            np.asarray(weights, dtype=np.float64)
            if weights is not None
            else np.zeros((len(self.actions), self._n))
        )
        self._rng = np.random.default_rng(seed)
        self._seed = seed

    def scores(self, features: np.ndarray) -> np.ndarray:
        return self.W @ np.asarray(features, dtype=np.float64)

    def choose(self, features: np.ndarray, k: int = 2) -> list[str]:
        s = self.scores(features)
        n = len(self.actions)
        k = max(1, min(int(k), n))
        order = sorted(range(n), key=lambda i: (-float(s[i]), i))
        picks = order[:k]
        if self._rng.random() < self.epsilon:
            rest = [i for i in range(n) if i not in picks]
            if rest:
                picks[-1] = int(self._rng.choice(rest))
        return [self.actions[i] for i in picks]

    def update(self, features: np.ndarray, chosen: list[str], reward: float) -> None:
        f = np.asarray(features, dtype=np.float64)
        for name in chosen:
            if name in self.actions:
                self.W[self.actions.index(name)] += self.lr * float(reward) * f

    def to_dict(self) -> dict:
        return {
            "type": "contextual",
            "actions": self.actions,
            "n_features": self._n,
            "lr": self.lr,
            "epsilon": self.epsilon,
            "seed": self._seed,
            "weights": [[round(float(x), 6) for x in row] for row in self.W],
        }


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #
def save_policy(policy: DispatchPolicy, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(policy.to_dict(), fh, indent=2)


def load_policy(path: str, actions: list[str] | None = None) -> DispatchPolicy:
    """Load a checkpoint; missing/unknown files degrade to the heuristic."""
    actions = actions or ACTIONS
    if not os.path.exists(path):
        return HeuristicPolicy(actions)
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return HeuristicPolicy(actions)
    kind = data.get("type")
    acts = data.get("actions") or actions
    if kind == "bandit":
        return BanditPolicy(acts, epsilon=data.get("epsilon", 0.15),
                            seed=data.get("seed", 0), values=data.get("values"),
                            counts=data.get("counts"))
    if kind == "contextual":
        return ContextualPolicy(acts, n_feat=data.get("n_features"),
                                lr=data.get("lr", 0.1), epsilon=data.get("epsilon", 0.1),
                                seed=data.get("seed", 0), weights=data.get("weights"))
    if kind == "ppo":
        from kairos.rl.ppo import PPOPolicy

        return PPOPolicy.from_dict(data)
    return HeuristicPolicy(actions)
