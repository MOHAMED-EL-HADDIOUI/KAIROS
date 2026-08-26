"""Prediction: forecasting, anomaly detection, Monte Carlo cascade, twin."""

from __future__ import annotations

import math

import pytest

from kairos.graph import schema
from kairos.prediction.anomaly import AnomalyDetector, feed
from kairos.prediction.cascade import CascadeSimulator
from kairos.prediction.digital_twin import DigitalTwin
from kairos.prediction.forecast import Forecaster, NBEATSLite, holt, seasonal_naive


# -- forecasting -------------------------------------------------------------- #
def test_seasonal_naive_repeats_last_cycle():
    hist = [1.0, 2.0, 3.0] * 4
    assert seasonal_naive(hist, horizon=3, season=3) == [1.0, 2.0, 3.0]


def test_holt_damped_trend_shrinks_increments():
    pts = holt([1.0] * 10 + [5.0], horizon=6)
    # damped trend: forecasts rise monotonically but converge
    assert all(pts[i] <= pts[i + 1] + 1e-9 for i in range(len(pts) - 1))
    incs = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
    assert all(incs[i] >= incs[i + 1] - 1e-9 for i in range(len(incs) - 1))


def test_nbeats_lite_fit_predict():
    model = NBEATSLite(lookback=6, horizon=4, hidden=8, seed=0, epochs=25)
    hist = [math.sin(i / 3.0) for i in range(30)]
    model.fit(hist)
    preds = model.predict()
    assert len(preds) == 4 and all(math.isfinite(p) for p in preds)


def test_forecaster_auto_and_intervals():
    fc = Forecaster(hidden=8, seed=0)
    out = fc.forecast([1.0, 2.0, 3.0], horizon=3)
    assert out["method"] == "holt"
    assert len(out["points"]) == len(out["lower"]) == len(out["upper"]) == 3
    assert all(lo <= pt <= hi
               for lo, pt, hi in zip(out["lower"], out["points"], out["upper"],
                                     strict=True))
    empty = fc.forecast([], horizon=2)
    assert empty["method"] == "constant" and empty["points"] == [0.0, 0.0]


def test_forecaster_long_history_uses_model_or_fallback():
    fc = Forecaster(hidden=8, seed=0, lookback=8)
    hist = [float(i % 7) for i in range(24)]
    out = fc.forecast(hist, horizon=4)
    assert out["method"] in ("nbeats", "holt")
    assert len(out["points"]) == 4 and all(math.isfinite(p) for p in out["points"])


# -- anomaly detection --------------------------------------------------------- #
def test_anomaly_detector_flags_spike():
    det = AnomalyDetector(window=4, min_samples=4, epochs=25, seed=3)
    key = "tw:severity"
    baseline = [1.0, 1.05, 0.95, 1.02, 0.98, 1.03, 0.97, 1.01]
    feed(det, key, baseline)
    assert det.fitted(key)
    pre = det.score(key)
    post = det.observe(key, 9.0)
    assert post["fitted"] and post["samples"] == 9
    assert post["score"] > pre["score"], "a 9x spike must raise the score"


def test_anomaly_score_without_history_is_neutral():
    det = AnomalyDetector(window=4, min_samples=4, epochs=5, seed=0)
    result = det.observe("never-seen", 0.5)
    assert result["fitted"] is False and result["score"] == 0.0


# -- cascade simulation ---------------------------------------------------------- #
def test_cascade_simulation_backend_agnostic(supply_chain_graph):
    runs = 400
    seed_node = schema.entity_id("Taitung earthquake")
    sim = CascadeSimulator(supply_chain_graph, runs=runs, seed=11)
    res = sim.simulate([seed_node], severity={seed_node: 1.0})

    assert res["backend"] in ("python", "rust")
    assert res["runs"] == runs
    by_id = {n["id"]: n for n in res["nodes"]}
    port = schema.entity_id("Kaohsiung Port")
    chips = schema.entity_id("semiconductor supply chain")
    autos = schema.entity_id("automotive production")
    for nid in (port, chips):
        assert nid in by_id
        assert 0.0 <= by_id[nid]["probability"] <= 1.0
    # probability decays (or holds) along the causal chain
    assert by_id[chips]["probability"] <= by_id[port]["probability"] + 1e-9
    if autos in by_id:
        assert by_id[autos]["min_depth"] > by_id[chips]["min_depth"]


def test_cascade_deterministic_per_seed(supply_chain_graph):
    seed_node = schema.entity_id("Taitung earthquake")
    a = CascadeSimulator(supply_chain_graph, runs=200, seed=42).simulate([seed_node])
    b = CascadeSimulator(supply_chain_graph, runs=200, seed=42).simulate([seed_node])
    pa = {n["id"]: n["probability"] for n in a["nodes"]}
    pb = {n["id"]: n["probability"] for n in b["nodes"]}
    assert pa == pb


# -- digital twin ------------------------------------------------------------------ #
def test_digital_twin_remove_intervention(supply_chain_graph):
    center = schema.entity_id("Taitung earthquake")
    twin = DigitalTwin(supply_chain_graph, center, depth=3, runs=300, seed=5)
    rollout = twin.rollout(severity=1.0)
    assert rollout["nodes"]

    removed = schema.entity_id("Kaohsiung Port")
    cmp = twin.compare(remove=removed, severity=1.0)
    assert {"baseline", "intervention", "node_deltas",
            "delta_mean_total_impact"} <= set(cmp)
    base_ids = {n["id"] for n in cmp["baseline"]["nodes"]}
    inter_ids = {n["id"] for n in cmp["intervention"]["nodes"]}
    assert removed in base_ids and removed not in inter_ids

    summary = twin.summary()
    assert summary["center"] == center and summary["causal_edges"] >= 3


def test_compare_requires_xor_intervention(supply_chain_graph):
    twin = DigitalTwin(supply_chain_graph, schema.entity_id("Taitung earthquake"))
    with pytest.raises(ValueError):
        twin.compare()
    with pytest.raises(ValueError):
        twin.compare(remove="ent:a", weaken=("ent:b", "ent:c"))
