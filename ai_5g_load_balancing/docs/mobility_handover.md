# Mobility and handover benchmark

From the repository root, run:

```sh
python -m ai_5g_load_balancing.mobility_benchmark --output artifacts/ran_mobility.json
```

The ordinary RAN simulator uses immediate associations by default. Pass a
`MobilityConfig` to `NetworkEnvironment` to enable the same mobility
state machine for policy-based association and reinforcement-learning
actions. The environment samples the primary carrier's LOS received-power
proxy once per cell and UE each slot. A requested target must exceed the
serving cell by the hysteresis margin and remain the candidate for the
time-to-trigger duration. A switch may interrupt user-plane service and
leave demand in the queue until scheduling resumes.

Association policies that score end-to-end paths can set
`require_signal_gain=False` to admit a viable target with weaker
received power. The target must still meet the failure threshold.

If the serving signal stays below the failure threshold for the configured
failure timer, the UE disconnects. Reattachment requires both elapsed
recovery delay and an eligible signal at or above the recovery threshold.
Initial acquisition and recovery are separate events from handover. The
model counts a ping-pong when two consecutive handovers reverse direction
within the configured window. Timers use simulated slots; a condition first
observed at the start of one slot must remain true until a slot at or beyond
its deadline. The mobility-enabled telemetry counts accepted association
changes as successful handovers. Interruption and coverage outcomes are
available separately in the per-user metrics.

The benchmark replays both policies on the same trajectories at 1.5 m/s
and 12 m/s. Both use a 0.2 s handover interruption and identical failure
and recovery settings. The guarded policy adds a 3 dB margin and 0.3 s
time-to-trigger. It uses two co-channel cells, mean LOS/NLOS link powers
with fast fading disabled, and one constant-rate control flow. The JSON
includes the per-slot trace, handovers, ping-pongs, time without radio
service, failures, recoveries and fifth-percentile cell-edge throughput.
Cell-edge samples are slots where the two cells' received powers are
within 3 dB, including outage slots.

| Route | Speed | Immediate | Guarded |
|---|---|---|---|
| Cell boundary | Both speeds | 3 handovers, 2 ping-pongs, 0.60 s without service | 1 handover, 0 ping-pongs, 0.20 s without service |
| Coverage gap | Pedestrian | 1 failure, 1 recovery, 32.70 s without service | 1 failure, 1 recovery, 32.70 s without service |
| Coverage gap | Vehicular | 1 failure, 1 recovery, 3.80 s without service | 1 failure, 1 recovery, 3.80 s without service |

These are controlled scenario results. The received-power thresholds and
timers are illustrative simulator inputs. The benchmark models radio service
availability at slot resolution. It does not simulate full handover signalling,
protocol timers, or packet-level reliability.

The [handover interface extension](handover_interfaces.md) adds optional
Xn and N2 preparation ahead of the same radio interruption model.
