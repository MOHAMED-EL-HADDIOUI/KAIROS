"""Train the meta-agent dispatch policy offline and checkpoint it to JSON.

Usage::

    python -m kairos.rl.train_meta_agent --algo bandit --iters 500
    python -m kairos.rl.train_meta_agent --algo ppo --iters 120 --batch 16
    kairos-train-meta --algo contextual --out checkpoints/meta_policy.json

The resulting checkpoint is picked up automatically by
``load_policy(...)`` / the :class:`~kairos.agents.meta_agent.MetaAgent`.
"""

from __future__ import annotations

import argparse

import numpy as np

from kairos.rl.env import DispatchEnv
from kairos.rl.policy import ACTIONS, BanditPolicy, ContextualPolicy, save_policy
from kairos.rl.ppo import PPOPolicy, train_ppo


def train_bandit(iters: int, seed: int) -> tuple[BanditPolicy, list[float]]:
    env = DispatchEnv(seed=seed)
    policy = BanditPolicy(ACTIONS, seed=seed)
    rng = np.random.default_rng(seed + 1)
    curve: list[float] = []
    for _ in range(max(1, iters)):
        scenario = env.reset()
        k = int(rng.integers(1, len(ACTIONS)))
        chosen = policy.choose(scenario["features"], k=k)
        reward = env.reward(chosen, scenario["truth"])
        for name, credit in env.credits(chosen, scenario["truth"]).items():
            policy.update(scenario["features"], [name], credit)
        curve.append(reward)
    return policy, curve


def train_contextual(iters: int, seed: int) -> tuple[ContextualPolicy, list[float]]:
    env = DispatchEnv(seed=seed)
    policy = ContextualPolicy(ACTIONS, seed=seed)
    rng = np.random.default_rng(seed + 1)
    curve: list[float] = []
    for _ in range(max(1, iters)):
        scenario = env.reset()
        k = int(rng.integers(1, len(ACTIONS)))
        chosen = policy.choose(scenario["features"], k=k)
        reward = env.reward(chosen, scenario["truth"])
        for name, credit in env.credits(chosen, scenario["truth"]).items():
            policy.update(scenario["features"], [name], credit)
        curve.append(reward)
    return policy, curve


def _report(algo: str, curve: list[float], path: str) -> None:
    window = max(1, len(curve) // 10)
    head = float(np.mean(curve[:window])) if curve else 0.0
    tail = float(np.mean(curve[-window:])) if curve else 0.0
    print(f"[train_meta_agent] algo={algo} episodes={len(curve)}")
    print(f"[train_meta_agent] mean reward: first {head:+.3f} -> last {tail:+.3f}")
    print(f"[train_meta_agent] checkpoint written to {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the KAIROS meta-agent dispatch policy")
    parser.add_argument("--algo", choices=["bandit", "contextual", "ppo"], default="bandit")
    parser.add_argument("--iters", type=int, default=500, help="episodes (bandit/contextual) "
                                                               "or batches (ppo)")
    parser.add_argument("--batch", type=int, default=16, help="ppo batch size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="checkpoints/meta_policy.json")
    args = parser.parse_args(argv)

    if args.algo == "bandit":
        policy, curve = train_bandit(args.iters, args.seed)
    elif args.algo == "contextual":
        policy, curve = train_contextual(args.iters, args.seed)
    else:
        env = DispatchEnv(seed=args.seed)
        policy, curve = train_ppo(env, PPOPolicy(ACTIONS, seed=args.seed),
                                  iterations=args.iters, batch_size=args.batch)

    save_policy(policy, args.out)
    _report(args.algo, curve, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
