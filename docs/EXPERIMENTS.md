# Reproducing the experiments

Run commands from the repository root. See the [README](../README.md) for
installation. Use the same interpreter for tests and experiments. On Windows,
`& .venv/Scripts/python.exe` can replace `python` if that environment
contains the dependencies.

| Experiment | Smoke configuration | Main comparison |
|---|---|---|
| `baseline` | [baseline_smoke.json](../configs/baseline_smoke.json) | Empirical and theoretical LS/LMMSE, perfect CSI, power and received SNR, pilot overhead and cluster sizes |
| `wireless` | [wireless_smoke.json](../configs/wireless_smoke.json) | Topology, shadowing, LOS, spatial covariance, pilot reuse and association |
| `fronthaul` | [fronthaul_smoke.json](../configs/fronthaul_smoke.json) | Raw pilots, local CSI and local combining under shared per-AP data budgets |
| `distributed` | [distributed_smoke.json](../configs/distributed_smoke.json) | Local, central and graph-limited conditioning, rounds, quantization and scalability |
| `asynchronous` | [asynchronous_smoke.json](../configs/asynchronous_smoke.json) | Fresh and stale observations, predicted CSI, Doppler, fibre length, loss and update periods |
| `optical` | [optical_smoke.json](../configs/optical_smoke.json) | Raw digital and rank-limited optical or hybrid pilots, noise and coefficient precision |
| `learning` | [learning_smoke.json](../configs/learning_smoke.json) | Model mismatch, independent test topologies, AP counts, message quantisation and capacity |
| `energy` | [energy_smoke.json](../configs/energy_smoke.json) | Factorial pilot/cluster/quantisation search with model-based energy and Pareto fronts |
| `orchestration` | [orchestration_smoke.json](../configs/orchestration_smoke.json) | Fixed, threshold and nominal-score policies across changing link-state windows |

Use the [suite configuration](../configs/suite_smoke.json) for the full
smoke suite. It also collects 15 selected figures into a
`figures/` subdirectory of the suite output. For a longer wireless run
with ten seeds, 4,096 blocks and up to 64 APs, use
[wireless_research.json](../configs/wireless_research.json).

```sh
python -m ai_5g_load_balancing.cell_free experiment fronthaul --config configs/fronthaul_smoke.json --output artifacts/csi_fronthaul
python -m ai_5g_load_balancing.cell_free experiment suite --config configs/suite_smoke.json --output artifacts/csi_suite
```

The original benchmark still accepts `--topology` and the existing flags.
Use `--no-plots` for JSON and CSV only. The research commands export raw
rows in CSV and JSON. JSON includes the requested configuration, per-run
overrides and seeds, UTC execution time, elapsed simulation runtime, software
versions, source commit and working-tree status when available. Run from a
clean commit when creating archival figures.

Most sweeps change one factor at a time around the configured defaults.
Energy uses a full factorial grid. Within an algorithm comparison, the
topology, blocks, pilot assignment, transmit powers, and channel/noise
draws are held constant. Sweeps that change pilot length hold the configured
per-pilot-symbol transmit power constant unless they explicitly target
received SNR. Changing dimensions may change the generated draw shape;
pairing applies to algorithms within each scenario.

Aggregate JSON gives one mean, sample standard deviation and conservative
two-sided 95% Student interval per seed group, alongside the number of
independent seeds and the total block count. Paired differences subtract
a named reference within each matched seed and condition. With one seed
the variance and interval are null. The distributions are small-sample
approximations, especially for ratios and nonlinear SE. Baseline rows
add block-level Monte Carlo standard errors and convergence checkpoints.
Within an asynchronous trajectory successive blocks are correlated, so
intervals use independent seeds rather than treating those blocks as
independent observations.

## Validation and scalability study

```sh
python -m ai_5g_load_balancing.cell_free.research_validation
```

The command runs the independent scalar and dense covariance checks,
quantized neighborhood cooperation at 8–64 APs, and an optical mesh
angle-offset experiment. Allow several minutes for the full sweep.
It writes one JSON report and four PNGs to
`artifacts/` by default. To regenerate the figures embedded in the
repository from an existing report, run
`python -m ai_5g_load_balancing.cell_free.research_validation --render-only --figures docs/figures`.
[Study configuration](../configs/research_validation.json) · [Manuscript draft](CSI_MANUSCRIPT.md)
