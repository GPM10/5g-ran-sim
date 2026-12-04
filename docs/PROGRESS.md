# Cell-free CSI research progress

## Starting audit

The original CLI ran on the five-AP reference topology with eight UEs, four
antennas per AP, 512 blocks and seed 42. For three cooperating APs and reused
pilots, empirical versus analytical NMSE was 0.6679 versus 0.6717 for LS and
0.1707 versus 0.1736 for LMMSE. Perfect CSI gave zero estimation error.
Five pre-existing, untracked tests passed. Their files were preserved.

- `topology.py` provides geometry and the legacy macro/micro layout. The
  benchmark uses 3-D AP-to-UE distance, AP antenna height, a 1 m minimum
  distance and Friis power gain at 1 m followed by a configurable power law.
  Frequency is expressed in GHz at the interface and converted to Hz.
- `phy.py` generates unit-power circular complex normals and scales coefficients
  of shape `(AP, antenna, UE)` by the square root of the large-scale gain.
  Unit-norm pilot projection yields a factor of sqrt(pilot symbols × transmit
  power), with independent projected noise of variance sigma² per complex
  sample. Reused pilots sum the co-pilot channels. The LS and LMMSE weights
  and error expressions agree with that observation model.
- `benchmark.py` applies conjugate maximum-ratio weights within each UE's
  cluster, retaining all UE interference. It estimates the equal-power uplink
  use-and-then-forget bound from Monte Carlo moments and applies the uplink
  data fraction (coherence symbols minus pilot symbols)/coherence symbols.
  Its NMSE normalises accumulated squared error by expected channel power.
  Channel draws are paired across pilot scenarios and estimators. Projected
  noise uses independent streams across pilot scenarios.
- The legacy noise input is a configurable receiver noise power in dBm, with
  no thermal bandwidth or noise figure inferred. Baseline sweeps and plots,
  arbitrary deployment, richer propagation, transport and cooperative
  estimation were absent. Tests lacked independent distribution, unit,
  invalid-input, and experiment-export checks.
- NumPy, SciPy and Matplotlib import successfully in the working interpreter.
  PyTorch is listed by the existing simulator but absent in that interpreter.
  The local `.venv` exists and is already ignored. There are zero tracked
  environment files, so no index cleanup is required.

## Implementation checklist

- [x] **1. Baseline validation.** Preserve the reference CLI and schema.
  Guard power conversion and zero-weight SE. Check variance, analytical
  MSE, reproducibility, and invalid inputs in `test_csi_baseline.py`.
  Export six figures from the baseline sweep. The rerun matched the
  original JSON byte-for-byte.
- [x] **2. Wireless model.** Add geometry and separable AP/antenna covariance
  in `channel_models.py`, clustering and pilot allocation modules, and
  paired scenario traces. Validate covariance, power and local LMMSE.
  Sweep deployments up to 64 APs. Resource-aware clustering remains a
  follow-on investigation.
- [x] **3. Digital optical fronthaul.** Implement `fronthaul.py`, its FIFO
  and quantizer, and the `fronthaul` benchmark. Check distortion, service
  time, loss, AP coverage and payload comparisons. Phase 4 evaluates the
  distributed combined-data split and Phase 5 evaluates ageing with fibre
  length. The digital reliability abstraction uses configured outage/loss.
- [x] **4. Distributed CSI.** Implement Gaussian subset conditioning and
  bounded neighbor relays in `distributed_csi.py`. Validate that an ideal
  fully connected exchange reaches the centralized reference, and that
  independent channels gain no side information. Sweep rounds, quantization,
  spatial correlation and network size. The model priors are provisioned.
- [x] **5. Asynchronous CSI.** Implement stationary temporal correlation
  and timestamped queues in `channel_dynamics.py` and `async_network.py`.
  Validate causality and compare stale, rejection and prediction policies.
  The first-order exponential model is the temporal baseline.
- [x] **6. Abstract optical processing.** Implement passive coherent
  projection and digital estimation in `optical_processing.py`.
  Validate the unitary limit and downstream rank/bit accounting.
  Sweep rank, noise, precision and phase error. Hardware calibration
  remains future work.
- [x] **7. Learning baseline.** Train a local MLP and a GraphSAGE-style
  residual model in `learning.py`. Evaluate disjoint topology splits
  and test quantization, capacity, pilot power and AP count. Reuse the
  verified architectural pattern from the GraphSAGE paper. The linked
  external GNN repository was unavailable to the GitHub connector.
  GCN/GAT, temporal models and joint communication/energy loss remain open.
- [x] **8. Model-based energy.** Validate per-block energy accounting
  and Pareto extraction in `energy_model.py`. Run the paired grid and
  export accuracy/energy and accuracy/communication figures.
- [x] **9. Offline adaptive baseline.** Compare fixed, threshold and
  greedy nominal-score actions in `orchestration.py` on common link-state
  windows. Optional live RIC integration, DQN and PPO remain open.
- [x] **10. Paired smoke evaluation.** Run scenarios spanning ideal wireless,
  contamination, constrained fronthaul, asynchrony, optical processing,
  model mismatch, energy and scale. Preserve paired seed differences,
  uncertainty and ablations. The larger wireless configuration, broader
  temporal learning ablations and cross-model hardware comparisons remain
  research work.
- [x] **11. Reproducibility.** Add configurations, CLI tests, raw CSV and
  JSON export, seed aggregates, version metadata and PNG/SVG figures.
  No new dependencies are required beyond NumPy, Matplotlib and the existing
  optional PyTorch stack.
- [x] **12. Portfolio deliverables.** Provide the system model, technical
  report, references, interview notes and a reproducible 15-figure collection.

The [experiment guide](EXPERIMENTS.md) gives commands and configurations.
The [research report](RESEARCH_REPORT.md) records measured outcomes and
limitations.

[Demir, Björnson and Sanguinetti, Foundations of User-Centric Cell-Free Massive MIMO](https://arxiv.org/abs/2108.02541)
