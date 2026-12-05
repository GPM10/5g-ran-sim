# Packet scheduling and QoS benchmark

The benchmark replays identical traffic under round robin, the simulator's
proportional-fair heuristic, and deadline-aware scheduling. It uses one
cell with three latency-sensitive UEs and six bulk UEs. Offered rates
increase from second 3 through second 8 of a 12-second run. The same
topology, mean-power radio links, and traffic trace are used for each
scheduler.

```powershell
python -m ai_5g_load_balancing.qos_benchmark --output artifacts/ran_qos.json --plot artifacts/ran_qos.png
```

Set `qos_config=QosConfig()` on `NetworkEnvironment` to opt in to packet
queues on both the policy and RL simulation paths. The selected
`scheduler_mode` is `rr`, `pf`, or `deadline`. Each UE's offered traffic
is packetized into fixed 1,500-byte packets by default. Fractional bits
carry into the next slot, and latency starts when a full packet is formed.
Packets wait in FIFO order within each UE. A packet that cannot finish by
its deadline expires, including any partially transmitted packet. Carrier
capacities are combined during a slot before draining that UE's queue.

Round robin rotates ties in resource-block allocation. Proportional
fair uses inverse smoothed UE throughput as its fairness weight. The
deadline scheduler initially reserves 25% of block capacity for rotating
equal-share allocation among active UEs. It allocates the remaining blocks
in order of head-of-line packet expiry, up to each flow's remaining demand,
and returns any surplus to fair allocation.

The JSON distinguishes radio throughput, which counts bits sent even
when a packet later expires, from goodput, which counts completed packets.
The deadline miss percentage uses resolved packets as the denominator.
Packets still queued at the end of the run are reported separately.
The p95 measure uses completed packets only. The reported minimum
per-UE goodput during the burst provides a check on bulk service.

| Scheduler | Latency-sensitive p95 | Latency-sensitive misses | Bulk p95 | Bulk goodput |
|---|---:|---:|---:|---:|
| Round robin | 19.73 ms | 55.3% | 78.37 ms | 1.66 Mbit/s |
| Proportional fair | 19.73 ms | 70.6% | 75.87 ms | 1.66 Mbit/s |
| Deadline-aware | 14.93 ms | 9.8% | 144.73 ms | 2.54 Mbit/s |

During the burst, the lowest goodput among the six bulk UEs was
0.235 Mbit/s with deadline-aware scheduling and 0.034 Mbit/s with
either baseline.

These are synthetic radio-queue results for the supplied workload. The
benchmark models one traffic flow per UE and radio service at a fixed
rate within each slot. It does not model packet delays in the core or
transport or validate service against a deployment standard.
