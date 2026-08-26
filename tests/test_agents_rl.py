"""Agent swarm + RL routing: specialists, meta-agent merge, policies, trainers."""

from __future__ import annotations

from kairos.agents.meta_agent import MetaAgent
from kairos.agents.specialists import build_all
from kairos.core.events import RiskAssessment
from kairos.rl.env import DispatchEnv
from kairos.rl.policy import (
    ACTIONS,
    BanditPolicy,
    ContextualPolicy,
    HeuristicPolicy,
    context_features,
    load_policy,
    n_features,
    save_policy,
)
from kairos.rl.ppo import PPOPolicy, train_ppo


# -- specialist agents -------------------------------------------------------- #
def test_build_all_specialist_domains(registry):
    agents = build_all(registry.llm, registry.graph, registry.memory)
    assert set(agents) == {"climate", "economic", "geopolitical", "health"}


def test_specialist_reaches_hypothesis(registry, quake_events):
    agents = build_all(registry.llm, registry.graph, registry.memory)
    run = agents["economic"].run(quake_events[:1])
    assert run.error is None
    assert run.steps >= 3
    assert run.hypotheses, "MockLLM protocol emits a hypothesis by step 3"
    hyp = run.hypotheses[0]
    assert 0.0 <= hyp.confidence <= 1.0 and 0.0 <= hyp.severity <= 1.0
    assert hyp.event_ids == [quake_events[0].id]
    dumped = run.to_dict()
    assert dumped["domain"] == "economic" and dumped["traces"]


# -- meta-agent ----------------------------------------------------------------- #
def test_meta_agent_dispatch_and_merge(registry, quake_events):
    meta = MetaAgent(registry=registry, policy=HeuristicPolicy())
    chosen = meta.dispatch(quake_events)
    assert chosen and set(chosen) <= set(ACTIONS)
    assert {"climate", "economic"} <= set(chosen)

    assessment = meta.assess(quake_events, scenario="unit-scenario")
    assert isinstance(assessment, RiskAssessment)
    assert assessment.scenario == "unit-scenario"
    assert assessment.hypotheses
    assert 0.0 <= assessment.risk_score <= 1.0
    assert assessment.summary and assessment.recommended_actions
    assert {h.domain for h in assessment.hypotheses} <= set(ACTIONS)


# -- routing policies -------------------------------------------------------------
def test_context_features_shape(quake_events):
    feats = context_features(quake_events)
    assert feats.shape == (n_features(),)
    climate_idx = ACTIONS.index("climate")
    econ_idx = ACTIONS.index("economic")
    health_idx = ACTIONS.index("health")
    assert feats[climate_idx] > 0  # earthquake keyword
    assert feats[econ_idx] > 0     # shortage / supply-chain keywords
    assert feats[health_idx] == 0.0


def test_heuristic_policy_matches_domains(quake_events):
    chosen = HeuristicPolicy().choose(context_features(quake_events), k=2)
    assert len(chosen) == 2
    assert {"climate", "economic"} <= set(chosen)


def test_bandit_learns_rewarded_arm():
    policy = BanditPolicy(seed=0)
    feats = context_features([])
    for _ in range(60):
        pick = policy.choose(feats, k=1)
        policy.update(feats, pick, 1.0 if pick[0] == "economic" else 0.0)
    assert policy.choose(feats, k=1) == ["economic"]


def test_contextual_policy_persist_roundtrip(tmp_path, quake_events):
    policy = ContextualPolicy(n_feat=n_features(), seed=1)
    feats = context_features(quake_events)
    policy.update(feats, ["climate"], 1.0)
    path = tmp_path / "policy.json"
    save_policy(policy, str(path))
    loaded = load_policy(str(path))
    assert isinstance(loaded, ContextualPolicy)
    assert loaded.choose(feats, k=2) == policy.choose(feats, k=2)


# -- environment & trainer -----------------------------------------------------------
def test_dispatch_env_rewards_correct_domain():
    env = DispatchEnv(seed=0)
    obs = env.reset()
    assert isinstance(obs, dict)
    good = env.reward(["climate"], truth=["climate"])
    bad = env.reward(["health"], truth=["climate"])
    assert good > bad

    credits = env.credits(["climate"], truth=["climate"])
    assert isinstance(credits, dict) and credits
    assert all(isinstance(v, (int, float)) for v in credits.values())

    reward, done = env.step(["climate"])
    assert done is True and isinstance(reward, float)


def test_train_ppo_smoke():
    env = DispatchEnv(seed=0)
    policy, curve = train_ppo(env, iterations=3, batch_size=8)
    assert isinstance(policy, PPOPolicy)
    assert len(curve) == 3 and all(isinstance(x, float) for x in curve)
    probs = policy.probs(context_features([]))
    assert probs.shape == (len(ACTIONS),)
    assert all(0.0 <= float(p) <= 1.0 for p in probs)  # per-action sigmoid
