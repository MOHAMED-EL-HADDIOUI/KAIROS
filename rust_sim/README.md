# rust_sim — KAIROS Monte Carlo hot path

A small Rust crate implementing the cascade-propagation kernel used by
`kairos.prediction.cascade`, exposed to Python through PyO3 as
`kairos_rust_sim.run_cascade`.

The pure-Python/numpy loop remains the reference implementation; when this
extension is importable, `CascadeSimulator` uses it transparently (the
simulation result reports `"backend": "rust"` instead of `"python"`).
Typical speedups are 10–50× on graphs with thousands of nodes × thousands
of runs. Everything works without it.

## Build & install

```bash
# one-time tooling
pip install maturin          # or: cargo install maturin

# build + install into the current environment
maturin develop --release     # inside a virtualenv
# or produce a wheel:
maturin build --release
pip install target/wheels/kairos_rust_sim-*.whl
```

Verify:

```python
import kairos_rust_sim
kairos_rust_sim.run_cascade([0], [1], [0.9], {0: 1.0}, 1000, 4, 0.65, 0.05, 7)
```

Then run any simulation — `CascadeSimulator(...).simulate(...)["backend"]`
should now read `"rust"`.

## Layout

- `src/lib.rs` — pure-Rust kernel (`simulate_cascade`, unit-tested) + PyO3 wrapper.
- Tests mirror the reference semantics: Bernoulli edge firing, decay
  attenuation, depth tracking, threshold cutoff, cycle safety, determinism.
