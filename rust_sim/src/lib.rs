//! Monte Carlo cascade propagation — the hot-path kernel for KAIROS.
//!
//! Mirrors the reference semantics of `kairos.prediction.cascade` exactly:
//! each run samples which causal edges fire (Bernoulli per confidence),
//! pushes impact outward from the seeds up to `max_depth` hops, attenuating
//! by `decay` per hop, and skips anything below `threshold`. Aggregates per
//! node: hit count, impact sum, worst-case impact, and first-reached depth.
//!
//! The core [`simulate_cascade`] is pure Rust and unit-tested here; the
//! `run_cascade` PyO3 binding exposes the same kernel to Python as
//! `kairos_rust_sim.run_cascade`, where it transparently replaces the
//! numpy loop when compiled.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64;
use std::collections::{HashMap, HashSet};

/// Aggregate result arrays, one slot per graph node.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeResult {
    pub hits: Vec<f64>,
    pub impact_sum: Vec<f64>,
    pub max_impact: Vec<f64>,
    pub depth_sum: Vec<f64>,
    pub depth_min: Vec<f64>,
    pub total_impact_sum: f64,
    pub affected_sum: u64,
}

/// One run of cascade propagation; fills per-node accumulators.
fn propagate(
    adj: &[Vec<(usize, f64)>],
    seeds: &[(usize, f64)],
    rng: &mut Pcg64,
    max_depth: usize,
    decay: f64,
    threshold: f64,
    acc: &mut CascadeResult,
) {
    let mut impact: HashMap<usize, f64> = seeds.iter().copied().collect();
    let mut first_depth: HashMap<usize, usize> =
        seeds.iter().map(|&(n, _)| (n, 0usize)).collect();
    let mut frontier: Vec<usize> = seeds.iter().map(|&(n, _)| n).collect();

    for depth in 1..=max_depth {
        if frontier.is_empty() {
            break;
        }
        let mut next: Vec<usize> = Vec::new();
        let mut seen: HashSet<usize> = HashSet::new();
        for &node in &frontier {
            let imp = impact[&node];
            if imp < threshold {
                continue;
            }
            for &(dst, conf) in &adj[node] {
                // Bernoulli edge fire, matching rng.random() >= conf -> skip
                if rng.gen::<f64>() >= conf {
                    continue;
                }
                let transmitted = imp * decay;
                if transmitted < threshold {
                    continue;
                }
                let current = impact.get(&dst).copied().unwrap_or(0.0);
                if transmitted > current {
                    impact.insert(dst, transmitted);
                    first_depth.entry(dst).or_insert(depth);
                    if seen.insert(dst) {
                        next.push(dst);
                    }
                }
            }
        }
        frontier = next;
    }

    let n_seeds = seeds.len();
    for (&node, &imp) in &impact {
        acc.hits[node] += 1.0;
        acc.impact_sum[node] += imp;
        if imp > acc.max_impact[node] {
            acc.max_impact[node] = imp;
        }
        let d = first_depth[&node] as f64;
        acc.depth_sum[node] += d;
        if d < acc.depth_min[node] {
            acc.depth_min[node] = d;
        }
    }
    acc.total_impact_sum += impact.values().sum::<f64>();
    acc.affected_sum += (impact.len().saturating_sub(n_seeds)) as u64;
}

/// Run the Monte Carlo cascade.
///
/// * `edges` — compact `(src, dst, confidence)` triple list
/// * `n_nodes` — node count (ids are dense indices)
/// * `seeds` — `(node, initial impact)` pairs
#[allow(clippy::too_many_arguments)]
pub fn simulate_cascade(
    edges: &[(usize, usize, f64)],
    n_nodes: usize,
    seeds: Vec<(usize, f64)>,
    runs: usize,
    max_depth: usize,
    decay: f64,
    threshold: f64,
    seed: u64,
) -> CascadeResult {
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes];
    let mut max_id = n_nodes.saturating_sub(1);
    for &(s, d, _c) in edges {
        max_id = max_id.max(s).max(d);
    }
    if max_id + 1 > adj.len() {
        adj.resize(max_id + 1, Vec::new());
    }
    for &(s, d, c) in edges {
        adj[s].push((d, c));
    }

    let mut acc = CascadeResult {
        hits: vec![0.0; adj.len()],
        impact_sum: vec![0.0; adj.len()],
        max_impact: vec![f64::NEG_INFINITY; adj.len()],
        depth_sum: vec![0.0; adj.len()],
        depth_min: vec![f64::INFINITY; adj.len()],
        total_impact_sum: 0.0,
        affected_sum: 0,
    };

    let mut rng = Pcg64::seed_from_u64(seed);
    for _ in 0..runs {
        propagate(
            &adj,
            &seeds,
            &mut rng,
            max_depth,
            decay,
            threshold,
            &mut acc,
        );
    }
    // normalize sentinels so no -inf leaks into Python
    for v in acc.max_impact.iter_mut() {
        if *v == f64::NEG_INFINITY {
            *v = 0.0;
        }
    }
    for v in acc.depth_min.iter_mut() {
        if *v == f64::INFINITY {
            *v = 0.0;
        }
    }
    acc
}

// --------------------------------------------------------------------------- //
// PyO3 bindings
// --------------------------------------------------------------------------- //

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Aggregate tuple returned to Python:
/// (hits, impact_sum, max_impact, depth_sum, depth_min, total, affected)
type CascadeTuples = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, u64);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn run_cascade(
    srcs: Vec<usize>,
    dsts: Vec<usize>,
    confs: Vec<f64>,
    seed_impact: HashMap<usize, f64>,
    runs: usize,
    max_depth: usize,
    decay: f64,
    threshold: f64,
    seed: u64,
) -> PyResult<CascadeTuples> {
    if srcs.len() != dsts.len() || srcs.len() != confs.len() {
        return Err(PyValueError::new_err(
            "srcs/dsts/confs must have equal length",
        ));
    }
    if seed_impact.is_empty() {
        return Err(PyValueError::new_err("at least one seed is required"));
    }
    let edges: Vec<(usize, usize, f64)> =
        srcs.into_iter().zip(dsts).zip(confs)
            .map(|((s, d), c)| (s, d, c))
            .collect();
    let n_nodes = seed_impact.keys().copied().max().map_or(1, |m| m + 1);
    let seeds: Vec<(usize, f64)> = seed_impact.into_iter().collect();
    let r = simulate_cascade(&edges, n_nodes, seeds, runs, max_depth, decay, threshold, seed);
    Ok((
        r.hits,
        r.impact_sum,
        r.max_impact,
        r.depth_sum,
        r.depth_min,
        r.total_impact_sum,
        r.affected_sum,
    ))
}

#[pymodule]
fn kairos_rust_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_cascade, m)?)?;
    Ok(())
}

// --------------------------------------------------------------------------- //
// tests
// --------------------------------------------------------------------------- //

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn single_edge_fires_at_its_confidence() {
        // A --0.5--> B, 20000 runs => B hit ~50% of runs
        let r = simulate_cascade(
            &[(0usize, 1usize, 0.5f64)],
            2,
            vec![(0usize, 1.0f64)],
            20_000,
            4,
            0.65,
            0.05,
            42,
        );
        assert!(approx(r.hits[0], 20_000.0, 1e-9));
        assert!(
            approx(r.hits[1] / 20_000.0, 0.5, 0.02),
            "B probability {}",
            r.hits[1] / 20_000.0
        );
        // B's mean impact ≈ decay * seed
        assert!(
            approx(r.impact_sum[1] / r.hits[1], 0.65, 0.01),
            "mean impact {}",
            r.impact_sum[1] / r.hits[1]
        );
        assert_eq!(r.depth_min[1], 1.0);
    }

    #[test]
    fn second_order_reaches_through_chain() {
        // A->B->C chain at conf 0.9 each; C should be reached most runs at depth 2
        let r = simulate_cascade(
            &[(0, 1, 0.9), (1, 2, 0.9)],
            3,
            vec![(0, 1.0)],
            20_000,
            4,
            0.65,
            0.05,
            7,
        );
        assert!(approx(r.hits[2] / 20_000.0, 0.81, 0.02));
        assert_eq!(r.depth_min[2], 2.0);
        // impact attenuates by decay per hop: 0.65^2
        assert_eq!(r.max_impact[2], 0.65 * 0.65);
    }

    #[test]
    fn threshold_stops_propagation() {
        // tiny decay makes transmitted impact fall below threshold immediately
        let r = simulate_cascade(&[(0, 1, 0.99)], 2, vec![(0, 0.1)], 1_000, 4, 0.5, 0.2, 3);
        assert_eq!(r.hits[1], 0.0); // 0.1*0.5 = 0.05 < 0.2
        assert!(approx(r.total_impact_sum, 100.0, 1e-9)); // only seeds counted
    }

    #[test]
    fn cycles_do_not_hang_and_seed_wins_max() {
        // A<->B cycle: propagation terminates, seed keeps its initial impact
        let r = simulate_cascade(
            &[(0, 1, 0.9), (1, 0, 0.9)],
            2,
            vec![(0, 1.0)],
            500,
            8,
            0.9,
            0.05,
            11,
        );
        assert_eq!(r.hits[0], 500.0);
        assert!(approx(r.max_impact[0], 1.0, 1e-9));
    }

    #[test]
    fn deterministic_given_same_seed() {
        let edges = [(0usize, 1usize, 0.7), (1usize, 2usize, 0.6)];
        let a = simulate_cascade(&edges, 3, vec![(0, 1.0)], 200, 3, 0.6, 0.05, 99);
        let b = simulate_cascade(&edges, 3, vec![(0, 1.0)], 200, 3, 0.6, 0.05, 99);
        assert_eq!(a, b);
    }
}
