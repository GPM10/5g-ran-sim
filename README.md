# 5G RAN simulator and cell-free CSI research

This repository pairs a 5G RAN load-balancing simulator with a physical-layer
research framework for user-centric cell-free massive MIMO. The research
question is how much useful channel state information (CSI) distributed access
points can acquire under wireless, optical fronthaul and energy constraints.
The [original simulator guide](ai_5g_load_balancing/README.md) covers the DQN,
RIC API, xApp, CU/DU, dashboards, and SD-WAN.

## Run the experiments

Use Python 3.10 or later. NumPy and Matplotlib cover the numerical experiments
and figures. Install PyTorch for the learning experiment and the full suite.

```sh
python -m pip install numpy matplotlib
python -m pip install torch
python -m unittest discover -v
python -m ai_5g_load_balancing.cell_free --output artifacts/cell_free_baseline.json
python -m ai_5g_load_balancing.cell_free experiment suite --config configs/suite_smoke.json --output artifacts/csi_suite
```

Run individual experiments by replacing `suite` with `baseline`, `wireless`,
`fronthaul`, `distributed`, `asynchronous`, `optical`, `learning`, `energy`,
or `orchestration` and passing its configuration in `configs/`. The
[experiment guide](docs/EXPERIMENTS.md) lists the controls and output files.

## System architecture

```mermaid
flowchart LR
    U[UE pilot transmissions] --> R[AP antenna arrays and pilot projection]
    R --> D[Digital fibre queue and CSI quantisation]
    R --> N[Local filtering and AP neighbor messages]
    R --> O[Coherent optical projection]
    N --> A[Timestamped conditioning and prediction]
    D --> C[CSI and uplink combining metrics]
    A --> C
    O --> C
    C --> E[Throughput and model-based energy evaluation]
```

The independent Rayleigh baseline implements LS, LMMSE and perfect CSI under
orthogonal and reused pilots. The extension adds scalable deployment, spatial
and temporal covariance, graph-constrained conditioning, passive optical
projection, a local MLP and a GraphSAGE-style residual estimator. It measures
selected-link NMSE, uplink use-and-then-forget spectral efficiency, payload
and latency, and model-based joules. See the [mathematical system model](docs/SYSTEM_MODEL.md).

## Results and limitations

For the original five-AP example with three serving APs per UE, 512 blocks
and seed 42, reused pilots gave empirical NMSE of **0.6679** for LS and
**0.1707** for LMMSE, compared with analytical values of **0.6717** and
**0.1736**. Perfect CSI gave zero estimation error.

The [research report](docs/RESEARCH_REPORT.md) gives the measured multi-seed
results and [interview notes](docs/INTERVIEW_NOTES.md) explain the model and
evidence. The optical processing study assumes coherent inputs to a passive
mesh. The energy model uses illustrative coefficients, and the orchestration
experiment uses advertised link capacity and nominal gains. Hardware
calibration, realistic optical impairment traces, and standards validation
are future work. [References](docs/REFERENCES.md)
