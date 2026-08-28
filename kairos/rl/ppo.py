"""PPO-lite: a numpy clipped-surrogate trainer for the dispatch policy.

The policy is a set of independent Bernoulli gates — one per specialist —
driven by linear logits over the context features, plus a linear value head
for advantage estimation. Training is plain batch gradient ascent on the PPO
clipped surrogate, computed by hand (no autograd needed at this scale).
"""

from __future__ import annotations

import numpy as np

from kairos.rl.policy import ACTIONS, DispatchPolicy, n_features

__all__ = ["PPOPolicy", "train_ppo"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class PPOPolicy(DispatchPolicy):
    """Per-domain Bernoulli dispatch policy trained with clipped PPO."""

    def __init__(
        self,
        actions: list[str] | None = None,
        n_feat: int | None = None,
        seed: int = 0,
        lr: float = 0.05,
        clip: float = 0.2,
        epochs: int = 4,
        value_coef: float = 0.5,
        W: np.ndarray | None = None,
        b: np.ndarray | None = None,
        vw: np.ndarray | None = None,
        vb: float = 0.0,
    ) -> None:
        self.actions = list(actions or ACTIONS)
        self._n = n_feat or n_features(self.actions)
        self.seed = int(seed)
        self.lr, self.clip, self.epochs, self.value_coef = lr, clip, epochs, value_coef
        rng = np.random.default_rng(seed)
        n_a = len(self.actions)
        self.W = W if W is not None else rng.normal(0.0, 0.05, (n_a, self._n))
        self.b = b if b is not None else np.zeros(n_a)
        self.vw = vw if vw is not None else np.zeros(self._n)
        self.vb = float(vb)
        self._rng = rng

    # -- inference --------------------------------------------------------- #
    def logits(self, features: np.ndarray) -> np.ndarray:
        return self.W @ np.asarray(features, dtype=np.float64) + self.b

    def probs(self, features: np.ndarray) -> np.ndarray:
        return _sigmoid(self.logits(features))

    def choose(self, features: np.ndarray, k: int = 2) -> list[str]:
        """Deterministic dispatch: gates above 0.5, capped at ``k``, min one."""
        p = self.probs(features)
        k = max(1, min(int(k), len(self.actions)))
        order = sorted(range(len(p)), key=lambda i: (-float(p[i]), i))
        picks = [i for i in order if float(p[i]) >= 0.5][:k]
        if not picks:
            picks = [order[0]]
        return [self.actions[i] for i in picks]

    def act(self, features: np.ndarray) -> tuple[np.ndarray, float]:
        """Stochastic rollout action (Bernoulli sample) and its log-prob."""
        p = np.clip(self.probs(features), 1e-6, 1.0 - 1e-6)
        a = (self._rng.random(len(p)) < p).astype(np.float64)
        if not a.any():  # never dispatch nobody
            a[int(np.argmax(p))] = 1.0
        logp = float(np.sum(a * np.log(p) + (1.0 - a) * np.log(1.0 - p)))
        return a, logp

    # -- training ------------------------------------------------------------- #
    def train_batch(self, episodes: list[dict]) -> dict:
        """One PPO update over episodes: {features, action, logp, reward}."""
        F = np.stack([np.asarray(e["features"], dtype=np.float64) for e in episodes])
        A = np.stack([np.asarray(e["action"], dtype=np.float64) for e in episodes])
        logp_old = np.asarray([e["logp"] for e in episodes], dtype=np.float64)
        R = np.asarray([e["reward"] for e in episodes], dtype=np.float64)

        values = F @ self.vw + self.vb
        adv = R - values
        std = float(adv.std())
        if std > 1e-8:
            adv = (adv - adv.mean()) / (std + 1e-8)

        for _ in range(self.epochs):
            z = F @ self.W.T + self.b  # (batch, actions)
            p = np.clip(_sigmoid(z), 1e-6, 1.0 - 1e-6)
            logp_new = A * np.log(p) + (1.0 - A) * np.log(1.0 - p)
            ratio = np.exp(logp_new - logp_old[:, None])
            surr1 = ratio * adv[:, None]
            surr2 = np.clip(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv[:, None]
            unclipped = surr1 <= surr2  # gradient flows only where min() picks surr1
            g_z = np.where(unclipped, ratio * adv[:, None], 0.0) * (A - p)
            batch = max(1, F.shape[0])
            self.W += self.lr * (g_z.T @ F) / batch
            self.b += self.lr * g_z.mean(axis=0)
            # value head: MSE toward observed returns
            v = F @ self.vw + self.vb
            g_v = v - R
            self.vw -= self.lr * self.value_coef * (F.T @ g_v) / batch
            self.vb -= self.lr * self.value_coef * float(g_v.mean())

        return {"mean_reward": float(R.mean()), "mean_value": float(values.mean())}

    # -- checkpointing ------------------------------------------------------ #
    def to_dict(self) -> dict:
        return {
            "type": "ppo",
            "actions": self.actions,
            "n_features": self._n,
            "seed": self.seed,
            "lr": self.lr,
            "clip": self.clip,
            "epochs": self.epochs,
            "value_coef": self.value_coef,
            "W": [[round(float(x), 6) for x in row] for row in self.W],
            "b": [round(float(x), 6) for x in self.b],
            "vw": [round(float(x), 6) for x in self.vw],
            "vb": round(float(self.vb), 6),
        }

    @classmethod
    def from_dict(cls, data: dict) -> PPOPolicy:
        return cls(
            actions=data.get("actions"),
            n_feat=data.get("n_features"),
            seed=data.get("seed", 0),
            lr=data.get("lr", 0.05),
            clip=data.get("clip", 0.2),
            epochs=data.get("epochs", 4),
            value_coef=data.get("value_coef", 0.5),
            W=np.asarray(data["W"], dtype=np.float64) if data.get("W") is not None else None,
            b=np.asarray(data["b"], dtype=np.float64) if data.get("b") is not None else None,
            vw=np.asarray(data["vw"], dtype=np.float64) if data.get("vw") is not None else None,
            vb=float(data.get("vb", 0.0)),
        )


def train_ppo(
    env,
    policy: PPOPolicy | None = None,
    iterations: int = 200,
    batch_size: int = 16,
    k: int = 2,
) -> tuple[PPOPolicy, list[float]]:
    """Collect rollout batches from ``env`` and update ``policy`` in place."""
    policy = policy or PPOPolicy(env.actions)
    curve: list[float] = []
    for _ in range(max(1, iterations)):
        episodes = []
        for _ in range(batch_size):
            scenario = env.reset()
            action, logp = policy.act(scenario["features"])
            reward = env.reward(
                [a for a, on in zip(env.actions, action, strict=True) if on > 0.5] or [
                    env.actions[int(np.argmax(action))]
                ],
                scenario["truth"],
            )
            episodes.append(
                {"features": scenario["features"], "action": action,
                 "logp": logp, "reward": reward}
            )
        stats = policy.train_batch(episodes)
        curve.append(stats["mean_reward"])
    return policy, curve
