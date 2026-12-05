# Xn and N2 handover signaling

The RAN simulator can use interface signaling to decide when a UE is
allowed to switch cells. Pass a `MobilityConfig` and a
`HandoverInterfaceConfig` to `NetworkEnvironment`. Both policy-driven
and reinforcement-learning association requests pass through the same
handover process. Supplying only the mobility configuration gives the
original radio-only behavior.

- **Xn-C preparation.** The source sends Handover Request to the target
  and waits for Handover Request Acknowledge. After the UE switches and
  resumes radio service, the target sends an N2 Path Switch Request and
  waits for acknowledgement.
- **N2 preparation.** The source sends Handover Required to the AMF.
  The AMF requests admission from the target and relays the result
  through Handover Command. The target sends Handover Notify after
  radio service resumes.
- **Selection and adverse conditions.** Set `mode="xn"`, `mode="n2"`,
  or use `"auto"` to choose Xn for configured cell pairs and N2 for
  other pairs. With `xn_pairs=None`, all distinct cells are connected
  for this abstraction. An empty tuple represents no Xn peers. Each
  procedure has a deadline. Loss can cause a timeout and retry wait,
  and a target can reject admission based on the previous radio slot's
  load. A changed candidate or radio-link failure cancels preparation.
  Late messages from a cancelled transaction cannot move the UE.

Message timestamps use simulated time. The radio checks preparation
at slot boundaries and keeps serving from the source while a request
is pending, subject to the radio-link failure rules. The configured
radio interruption begins only after an admitted handover. The
simulation represents cells as signaling endpoints and does not model
a separate mapping from cells to gNBs. This is a procedure-level
abstraction without XnAP/NGAP encoding, transport retransmission,
user-plane forwarding, or standards conformance. Path switch and
handover notification are signaling events. They do not modify packet
forwarding through the simulated UPF. [XnAP procedures](https://www.etsi.org/deliver/etsi_ts/138400_138499/138423/18.02.00_60/ts_138423v180200p.pdf#page=26) · [NGAP procedures](https://www.etsi.org/deliver/etsi_ts/138400_138499/138413/18.10.00_60/ts_138413v181000p.pdf#page=27)

## Reproduce the comparison

```sh
python -m ai_5g_load_balancing.mobility_benchmark --compare-interfaces --timestep-s 0.02 --output artifacts/ran_handover_interfaces.json
```

In the boundary scenario, Xn preparation completed in **20 ms** at
10 ms per hop, and N2 preparation completed in **80 ms** at 20 ms per
hop. Both then incurred the same configured **200 ms** radio interruption.
With Xn set to 200 ms per hop and a 300 ms preparation deadline,
neither route completed a handover. Preparation timed out 45 times
on the slower pedestrian traversal and five times on the vehicular
traversal. The UE remained on its source cell despite recording zero
radio-interruption time in that overlap scenario.

The report includes preparation time, time until the switch can execute
at a radio slot boundary, the final serving cell, and every attempted,
delivered or lost signaling message.

## Open the interactive replay

```sh
python -m ai_5g_load_balancing.handover_replay artifacts/ran_handover_interfaces.json
```

Open `artifacts/ran_handover_replay.html` in a browser. The report file
contains the replay data and works offline. The three maps share a playhead.
Select a case to inspect its signaling, then use the event arrows to step
through messages and timeouts. The service plot shows the full route and
its cell history. Click it to seek to a time. Route and mobility selectors
switch between the benchmark's four paired trajectories.
