# End-to-end QoS and WAN resilience benchmark

Two overlapping cells serve gateways in the east and west regions. The
application is in the west. Every radio delivery passes through its
serving region's rate-limited UPF queue. East traffic then crosses an
SD-WAN link, while west traffic reaches the application locally. Both
paths include a fixed 2 ms application ingress delay.

Five UEs in the overlap can use either cell. Four other UEs stay on
their local cells. Both policies run identical deadline-aware radio
scheduling, 20 ms radio handover interruptions, and the same offered
traffic. The seven-second burst starts at second 3. From second 4
through second 7 the WAN rate falls from 11 to 0.45 Mbit/s and its
propagation delay rises from 6 to 18 ms. The two UPFs process up to
9 and 8.5 Mbit/s. These are scenario parameters for a small testbed.

The load-aware baseline uses received power and measured radio load.
The deadline and path-aware policy uses the same radio measurements,
the UE queue, and observed UPF and WAN queue depth and link rate.
Its score normalises estimated delay by the UE's latency budget.
The policies reconsider association every 100 ms. Link changes are
visible only after an affected slot runs. In-flight packets follow
the route of the cell that completed their radio transmission.

```powershell
python -m ai_5g_load_balancing.resilience_benchmark --output artifacts/ran_resilience.json --plot artifacts/ran_resilience.png
```

| Policy | Latency-sensitive p95 | Latency-sensitive misses | Bulk p95 | Bulk misses |
|---|---:|---:|---:|---:|
| Load-aware | 23.39 ms | 27.7% | 103.90 ms | 23.2% |
| Deadline and path-aware | 14.87 ms | 0.0% | 27.90 ms | 13.2% |

The path-aware policy selected the west cell for all three
latency-sensitive UEs before the slowdown. During the slowdown it also
moved two flexible bulk UEs west. The fixed east UEs still faced WAN
congestion. The load-aware baseline took 0.75 s after normal link
conditions resumed to confirm recovery. The path-aware policy
maintained the latency-sensitive target throughout the slowdown.

Latency starts when a complete packet enters the radio queue and ends
when it arrives at the application. Delivered p95 includes late
deliveries. A missed deadline includes radio expiry, a UPF or WAN
buffer drop, or arrival after the deadline. The reported miss rate
excludes packets unresolved after the one-second drain and reports
those separately. Application goodput includes all delivered packets
and is normalised by the offered-traffic interval. The fifth-percentile
goodput is taken across UEs within each class.

Recovery is evaluated retrospectively on cohorts grouped by packet
generation time. It is the end of the first two consecutive
250 ms cohorts after the slowdown with at least 95% of latency-sensitive
packets delivered by deadline. A policy that meets that target in all
slowdown cohorts has no recovery requirement.

The benchmark uses a controlled topology with fixed mean radio power.
UPF and WAN service are finite FIFO queues with drop-tail admission.
They abstract packet forwarding and do not implement GTP-U, application
retransmission, or a full handover signaling transaction.
