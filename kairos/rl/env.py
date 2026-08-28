"""Synthetic dispatch environment for training the meta-agent policy.

Each episode samples a crisis scenario: 1–3 *ground-truth* domains become
active, a handful of synthetic events per active domain are generated from
the shared keyword pools (plus low-severity filler noise), and the policy is
scored on how well the specialists it dispatches cover the truth — recall
minus a cost per wasted specialist. Fully seeded, no network.

Domain activation follows :data:`DEFAULT_PRIOR` (natural-hazard domains fire
more often than health outbreaks). The skew is what makes the context-free
bandit trainable: with a uniform prior every fixed dispatch set scores the
same and there is nothing to learn.
"""

from __future__ import annotations

import numpy as np

from kairos.core.events import Event, GeoPoint, SourceType
from kairos.rl.policy import ACTIONS, DOMAIN_KEYWORDS, context_features

__all__ = ["DEFAULT_PRIOR", "DispatchEnv"]

#: per-domain activation weights (renormalised over whatever actions exist)
DEFAULT_PRIOR: dict[str, float] = {
    "climate": 0.35,
    "economic": 0.28,
    "geopolitical": 0.22,
    "health": 0.15,
}

_REGIONS = ("TW", "JP", "CN", "US", "EU", "BR", "IN", "KR", "PH", "GLOBAL")

_TEMPLATES = (
    "{kw} reported in {region}: emergency services mobilised",
    "Breaking: {kw} in {region}, officials assess impact",
    "{kw} fears grow in {region} as situation develops",
    "Satellite and field reports confirm {kw} in {region}",
)

_FILLER = (
    "Routine ministerial summit concludes with joint statement",
    "Cultural festival draws record crowds in capital",
    "Quarterly earnings beat modest expectations",
    "New rail link opens to commuters",
)


class DispatchEnv:
    """Scenario sampler + reward model for specialist dispatch."""

    def __init__(
        self,
        actions: list[str] | None = None,
        seed: int = 0,
        waste_cost: float = 0.08,
        max_fillers: int = 2,
        domain_prior: dict[str, float] | None = None,
    ) -> None:
        self.actions = list(actions or ACTIONS)
        self.waste_cost = float(waste_cost)
        self.max_fillers = int(max_fillers)
        prior = domain_prior if domain_prior is not None else DEFAULT_PRIOR
        default = 1.0 / max(1, len(self.actions))
        self.domain_prior = {a: float(prior.get(a, default)) for a in self.actions}
        self._prior = np.array(
            [self.domain_prior[a] for a in self.actions], dtype=np.float64
        )
        self.rng = np.random.default_rng(seed)
        self._scenario: dict | None = None

    # -- scenario generation ----------------------------------------------- #
    def _domain_events(self, domain: str) -> list[Event]:
        kws = DOMAIN_KEYWORDS[domain]
        n = int(self.rng.integers(1, 4))
        events = []
        for _ in range(n):
            kw = kws[int(self.rng.integers(0, len(kws)))]
            region = _REGIONS[int(self.rng.integers(0, len(_REGIONS)))]
            title = _TEMPLATES[int(self.rng.integers(0, len(_TEMPLATES)))].format(
                kw=kw, region=region
            )
            events.append(
                Event(
                    source=SourceType.SYNTHETIC,
                    title=title,
                    text=f"Synthetic training scenario: {kw} signal in region {region}.",
                    severity=round(float(self.rng.uniform(0.45, 1.0)), 3),
                    geo=GeoPoint(region=region),
                )
            )
        return events

    def reset(self) -> dict:
        """Sample a fresh scenario; returns events, features, and the truth."""
        n_true = int(self.rng.integers(1, len(self.actions) + 1))
        weights = self._prior.copy()
        idxs: list[int] = []
        for _ in range(n_true):  # without-replacement sampling ∝ prior
            total = float(weights.sum())
            if total <= 0.0:
                total, weights = 1.0, np.ones_like(weights)
            i = int(self.rng.choice(len(self.actions), p=weights / total))
            idxs.append(i)
            weights[i] = 0.0
        truth = sorted(self.actions[i] for i in idxs)
        events: list[Event] = []
        for domain in truth:
            events.extend(self._domain_events(domain))
        for _ in range(int(self.rng.integers(0, self.max_fillers + 1))):
            events.append(
                Event(
                    source=SourceType.SYNTHETIC,
                    title=_FILLER[int(self.rng.integers(0, len(_FILLER)))],
                    severity=round(float(self.rng.uniform(0.05, 0.25)), 3),
                )
            )
        # seeded shuffle
        order = self.rng.permutation(len(events))
        events = [events[i] for i in order]
        self._scenario = {
            "events": events,
            "features": context_features(events, self.actions),
            "truth": truth,
        }
        return self._scenario

    # -- reward ------------------------------------------------------------- #
    def reward(self, chosen: list[str], truth: list[str] | None = None) -> float:
        """Recall of ground-truth domains minus a per-wasted-specialist cost."""
        truth = truth if truth is not None else (self._scenario or {}).get("truth", [])
        chosen = list(dict.fromkeys(chosen))  # dedupe, keep order
        if not chosen or not truth:
            return 0.0
        hits = len(set(chosen) & set(truth))
        recall = hits / len(truth)
        wasted = len(set(chosen) - set(truth))
        return float(np.clip(recall - self.waste_cost * wasted, -1.0, 1.0))

    def credits(self, chosen: list[str], truth: list[str] | None = None) -> dict[str, float]:
        """Per-action decomposition of :meth:`reward`.

        A dispatched specialist earns its share of recall (``1/|truth|``) when
        it covers a true domain and ``-waste_cost`` when it does not; the
        credits sum exactly to the (unclipped) episode reward. Fine-grained
        credit assignment trains the bandit/contextual policies far faster
        than splitting the scalar reward evenly over the chosen set.
        """
        truth = truth if truth is not None else (self._scenario or {}).get("truth", [])
        chosen = list(dict.fromkeys(chosen))
        if not chosen or not truth:
            return {name: 0.0 for name in chosen}
        share = 1.0 / len(truth)
        return {
            name: (share if name in truth else -self.waste_cost) for name in chosen
        }

    def step(self, chosen: list[str]) -> tuple[float, bool]:
        """Dispatch ``chosen`` in the current scenario; returns (reward, done)."""
        if self._scenario is None:
            raise RuntimeError("call reset() before step()")
        return self.reward(chosen), True
