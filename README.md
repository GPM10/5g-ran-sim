# 5G RAN Simulator

A Python simulation testbed for studying how radio, mobility, and transport decisions affect mobile service. Run a small multi-cell network, replay an Xn or N2 handover, or trace packets from a radio queue through the core and WAN to an application. A companion cell-free massive MIMO framework studies distributed channel estimation under optical fronthaul constraints.

## Get started

Run commands from the repository root. Use Python 3.12 for a new environment to match the supplied container base images. Create it with `python -m venv .venv`, then activate it using `./.venv/Scripts/Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. With an existing Windows environment, `./.venv/Scripts/python.exe` also works in place of `python`.

```sh
python -m pip install -r ai_5g_load_balancing/requirements.txt
python -m ai_5g_load_balancing.main --steps 60 --no-plots --metrics-exporter none
python -m unittest discover -v
```

The demo compares strongest-signal and load-aware association and prints throughput, latency, queued traffic, cell load, SINR, and handovers. Remove `--no-plots` for interactive plots. Pass `--topology topologies/hotspot_dense.json` for the supplied multi-carrier hotspot layout.

The full requirements include PyTorch and the API/dashboard dependencies. For standalone mobility, QoS, WAN resilience, and numerical CSI experiments, install `numpy matplotlib`. The basic cell-free baseline uses NumPy alone. The DQN and learned CSI experiments use PyTorch.

## What you can study

| Area | Model and experiments |
|---|---|
| **Radio and load balancing** | Macro and small cells, multiple carriers, configurable 3D propagation, heterogeneous traffic, mobility traces, cell association, and resource-block scheduling. Includes heuristic baselines and a DQN training loop. |
| **Mobility and interfaces** | Hysteresis, time-to-trigger, interruption, radio-link failure, and recovery. Xn-C and N2 handover models add target admission, signaling delay, loss, and timeouts. E2, F1-C/F1-U, and N2/N3 telemetry provide simplified control and data-plane observations. |
| **QoS and resilience** | Packet queues compare round robin, proportional fair, and deadline-aware scheduling. An end-to-end benchmark compares radio-load and path-aware association through finite UPF and WAN queues during a traffic burst and link slowdown. |
| **Network control** | A FastAPI RIC-style service, xApp client, Streamlit dashboard, simplified CU/DU and core entities, slice and intent descriptors, and a multi-region SD-WAN simulation. |
| **Cell-free massive MIMO** | LS, LMMSE, and perfect CSI; pilot reuse; spatial and temporal correlation; quantized fronthaul; local, centralized, distributed, and asynchronous estimation; coherent optical projection; PyTorch baselines; and model-based energy trade-offs. |

### Architecture at a glance

```mermaid
flowchart LR
    U["UE traffic and mobility"] --> R["RAN association and scheduler"]
    R --> P["Regional UPF queue"]
    P --> W["SD-WAN link"]
    P --> A["Application"]
    W --> A
    R -. "metrics and actions" .-> C["RIC-style API"]
    C -.-> X["xApp and dashboard"]

    subgraph PHY["Cell-free PHY experiments"]
        T["Pilots and channel model"] --> F["Digital fronthaul or optical projection"]
        F --> S["CSI estimation and uplink combining"]
    end
```

The system-level simulator tracks user and network service over time. The cell-free suite runs its own coherence-block experiments using the shared topology schema. The two-region benchmark uses the packet-scheduled RAN and simulated-time transport; its queue results are separate from the live dashboard's interface telemetry.

## Reproduce the benchmarks

### Mobility and signaling replay

```sh
python -m ai_5g_load_balancing.mobility_benchmark --compare-interfaces --timestep-s 0.02 --output artifacts/ran_handover_interfaces.json
python -m ai_5g_load_balancing.handover_replay artifacts/ran_handover_interfaces.json
```

Open `artifacts/ran_handover_replay.html` in a browser. The offline replay shows Xn, N2, and slow Xn side by side, with a synchronized UE map, signaling timeline, and radio-service chart. Change the route or mobility profile to compare cell-boundary crossings and coverage gaps. Run the benchmark without `--compare-interfaces` to compare immediate and guarded handovers. [Mobility model](ai_5g_load_balancing/docs/mobility_handover.md) · [Interface procedures and replay guide](ai_5g_load_balancing/docs/handover_interfaces.md)

### Radio QoS and end-to-end resilience

```sh
python -m ai_5g_load_balancing.qos_benchmark --output artifacts/ran_qos.json --plot artifacts/ran_qos.png
python -m ai_5g_load_balancing.resilience_benchmark --output artifacts/ran_resilience.json --plot artifacts/ran_resilience.png
```

The first benchmark compares schedulers under the same burst in one cell. The second follows packets through two regions to measure application latency, deadline misses, goodput, and recovery after a WAN slowdown. [Radio QoS](ai_5g_load_balancing/docs/qos_scheduling.md) · [End-to-end benchmark](ai_5g_load_balancing/docs/end_to_end_resilience.md)

### Cell-free CSI and optical fronthaul

```sh
python -m ai_5g_load_balancing.cell_free --output artifacts/cell_free_baseline.json
python -m ai_5g_load_balancing.cell_free experiment suite --config configs/suite_smoke.json --output artifacts/csi_suite
```

The reference CLI reports analytical and simulated NMSE for orthogonal and reused pilots, with an uplink spectral-efficiency comparison. The suite adds configurable wireless deployments, fronthaul, distributed and asynchronous estimation, optical processing, learning, energy, and offline orchestration. It exports JSON and CSV metrics, paired seed statistics, and PNG/SVG figures. The full suite uses PyTorch; run an individual experiment to focus on one model. [Experiment configurations and commands](docs/EXPERIMENTS.md) · [System model](docs/SYSTEM_MODEL.md) · [Research report](docs/RESEARCH_REPORT.md)

Generated reports, plots, and the offline replay are written to the ignored `artifacts/` directory.

## Selected measured results

| Reproducible scenario | Result |
|---|---|
| [Pedestrian and vehicular cell-boundary replay](ai_5g_load_balancing/docs/mobility_handover.md) | Guarded handovers reduced ping-pongs from **2 to 0** and radio interruption from **0.60 s to 0.20 s** on each route. |
| [Xn and N2 preparation](ai_5g_load_balancing/docs/handover_interfaces.md) | Preparation took **20 ms over Xn** and **80 ms through N2** with the configured hop delays. Both successful paths then incurred **200 ms** of modeled radio interruption. |
| [Single-cell QoS burst](ai_5g_load_balancing/docs/qos_scheduling.md) | Deadline-aware scheduling reduced latency-sensitive misses from **55.3% to 9.8%** versus round robin. Bulk goodput rose from **1.66 to 2.54 Mbit/s**, while delivered bulk p95 rose from **78.37 to 144.73 ms**. |
| [Two-region WAN slowdown](ai_5g_load_balancing/docs/end_to_end_resilience.md) | Latency-sensitive deadline misses were **27.7%** under load-aware association and **0.0%** under the path-aware policy. The latter selected the local application path for latency-sensitive UEs before the slowdown. |
| [Six-AP correlated-channel CSI experiment](docs/RESEARCH_REPORT.md) | Three distributed rounds reduced mean NMSE from **0.1162 to 0.0676**, matching centralized LMMSE with **61,056 neighbor bits per coherence block**. |
| [Learned CSI under shadowing at 20 dBm](docs/RESEARCH_REPORT.md) | Approximate local LMMSE reached **0.0898** test NMSE and the GraphSAGE residual reached **0.0947**. |

Each result depends on the linked workload and model settings. RAN interfaces use abstract messages, timers, or telemetry. The packet benchmark uses finite queues without a wire-protocol implementation. The optical and energy values come from simulation assumptions and illustrative coefficients. See the [interface monitoring guide](ai_5g_load_balancing/docs/interface_monitoring.md) and [research limitations](docs/RESEARCH_REPORT.md#discussion-and-limitations).

### CSI research figures

| Numerical reference check | Distributed gain with scale |
|---|---|
| ![Simulated NMSE and spectral efficiency versus independent numerical references](docs/figures/numerical-validation.png) | ![Paired NMSE gain by AP count and link rate with 95% confidence intervals](docs/figures/distributed-scaling.png) |
| **Communication and covariance cost** | **Optical mesh sensitivity** |
| ![NMSE gain versus added bits per AP for dense and parametric covariance refresh](docs/figures/covariance-cost.png) | ![Calibrated and nominal optical decoders under mesh-angle offsets](docs/figures/optical-mesh.png) |

The [manuscript draft](docs/CSI_MANUSCRIPT.md) focuses on where neighboring pilot exchange improves CSI after charging for communication and covariance provisioning. The [numerical validation](docs/NUMERICAL_VALIDATION.md) derives the reference equations, and the [optical realism note](docs/OPTICAL_REALISM.md) explains what the mesh model captures and which assumptions require hardware measurements.

## Live API, xApp, and dashboard

After installing the full requirements, run these in three terminals from the root using the same environment:

```sh
# Terminal 1
python -m uvicorn ai_5g_load_balancing.ric_api:app --host 127.0.0.1 --port 8000

# Terminal 2
python -m ai_5g_load_balancing.xapp_agent --api-base http://127.0.0.1:8000 --steps 50

# Terminal 3
python -m streamlit run ai_5g_load_balancing/dashboard.py --server.port 8501
```

Open [the dashboard](http://127.0.0.1:8501) for the topology and KPI histories or [the API docs](http://127.0.0.1:8000/docs) for the simulator endpoints. `GET /metrics?advance=true` advances the simulation and returns a snapshot, `POST /actions` queues association actions, and `GET /history` returns KPI history. `/core`, `/e2`, `/slices`, and `/intents` expose the corresponding simulation models.

Set `TOPOLOGY_FILE` before starting the API to load a different topology. For an offline multi-region run, use `python -m ai_5g_load_balancing.multi_region --regions 2 --steps 20`. [Multi-region and slicing runbook](ai_5g_load_balancing/docs/sdwan_runbook.md) · [Telemetry guide](ai_5g_load_balancing/docs/telemetry_dashboard.md)

To compare a trained DQN with the built-in association policies, train a checkpoint and pass it to the demo:

```sh
python -m ai_5g_load_balancing.train_dqn --episodes 200 --steps 60 --output artifacts/dqn_weights.pt
python -m ai_5g_load_balancing.main --dqn-weights artifacts/dqn_weights.pt --steps 60 --no-plots --metrics-exporter none
```

The repository includes Docker Compose definitions. The current API and xApp container commands need package-aware entry points to match their relative imports. The local commands above use those package paths.

## Repository map

| Path | Start here for |
|---|---|
| [`ai_5g_load_balancing/`](ai_5g_load_balancing/) | Environment, topology loader, radio models, schedulers, controllers, API, and demo CLI |
| [`ai_5g_load_balancing/cell_free/`](ai_5g_load_balancing/cell_free/) | Cell-free PHY, CSI estimation, optical/fronthaul models, and experiment CLI |
| [`ai_5g_load_balancing/docs/`](ai_5g_load_balancing/docs/) | Simulator procedures, interface monitoring, mobility, QoS, core, and SD-WAN guides |
| [`configs/`](configs/) and [`topologies/`](topologies/) | Research experiment settings and network layouts |
| [`docs/`](docs/) | CSI derivations, experiment methodology, research report, and [references](docs/REFERENCES.md) |
| [`tests/`](tests/) | Numerical checks, simulator regression tests, and packet-delivery accounting |
