"""Timestamped AP processing and delayed neighbor observations."""

from dataclasses import asdict, dataclass, replace
from heapq import heappop, heappush
from itertools import count

import numpy as np

from .channel_dynamics import TemporalConfig
from .distributed_csi import CooperationGraph, JointLmmse, graph_links
from .fronthaul import LinkConfig, Quantization
from .scenarios import CsiMetrics, Scenario, ScenarioConfig


@dataclass(frozen=True)
class AsyncConfig:
    periods: tuple[int, ...] = (1, 2, 3)
    processing_jitter_seconds: float = 0
    deadline_age_blocks: int = 3
    outage_probability: float = 0
    degree: int = 2
    offset_updates: bool = True


def run_async(scenario: Scenario, timing: AsyncConfig, dynamics: TemporalConfig,
              optical: LinkConfig, seed: int, quantization: Quantization | None = None) -> list[dict]:
    """Evaluate every method on the same causal delivery and observation history."""
    dt = scenario.config.block_seconds
    if not timing.periods or any(not isinstance(p, int) or p <= 0 for p in timing.periods):
        raise ValueError("AP periods must be positive integers")
    if (not np.isfinite(timing.processing_jitter_seconds) or timing.processing_jitter_seconds < 0
            or not 0 <= timing.outage_probability <= 1 or timing.deadline_age_blocks < 0):
        raise ValueError("invalid AP delay, outage or expiry parameter")
    rho, doppler, coherence = dynamics.parameters(scenario.config.propagation.frequency_ghz, dt)
    graph = CooperationGraph.build(np.asarray(scenario.geometry()["ap_xy"]), timing.degree)
    links = graph_links(graph, optical, seed)
    aps = scenario.mask.shape[0]
    random = np.random.default_rng(np.random.SeedSequence([seed, 5]))
    solver = JointLmmse(scenario)
    names = ("Fresh local", "Asynchronous local", "Stale joint", "Age rejection", "Age-aware prediction")
    synchronous = "Ideal synchronous neighbors"
    metrics = {name: CsiMetrics(scenario) for name in (*names, synchronous)}
    received: list[dict[int, tuple[int, np.ndarray]]] = [dict() for _ in range(aps)]
    ready = []
    arrivals = []
    serial = count()
    ages_seen = []
    message_log = []
    update_count = 0
    age_errors: dict[int, list[float]] = {}
    trace = {name: [] for name in metrics}

    def record(dest: int, source: int, version: int, payload: np.ndarray) -> None:
        if source not in received[dest] or version > received[dest][source][0]:
            received[dest][source] = version, payload

    for block, (channel, pilots) in enumerate(scenario.trace(rho)):
        now = block * dt
        for ap, samples in enumerate(pilots):
            period = timing.periods[ap % len(timing.periods)]
            offset = ap % period if timing.offset_updates else 0
            if block % period == offset:
                # AP-specific base service speeds, with optional random computation delay.
                delay = timing.processing_jitter_seconds * (1 + ap % 3) * random.random()
                heappush(ready, (now + delay, next(serial), ap, block, samples))
                update_count += 1
        while ready and ready[0][0] <= now:
            compute, _, source, version, samples = heappop(ready)
            record(source, source, version, samples)
            packet = quantization.encode(samples) if quantization else None
            bits = samples.size * 128 if packet is None else packet.bit_count
            payload = samples if packet is None else packet.decode()
            for dest in graph.neighbors[source]:
                link = links[source, dest]
                message = link.send(bits + 64, version * dt, payload=payload, version=version,
                                    available=random.random() >= timing.outage_probability,
                                    computation_seconds=compute - version * dt)
                message_log.append(message)
                if message.arrival is not None:
                    heappush(arrivals, (message.arrival, next(serial), message))
        while arrivals and arrivals[0][0] <= now:
            _, _, message = heappop(arrivals)
            record(message.destination, message.source, message.version, message.payload)

        per_method = {name: [] for name in names[1:]}
        fresh_local = scenario.local.estimate(pilots)
        for ap, available in enumerate(received):
            observations = {source: payload for source, (_, payload) in available.items()}
            ages = {source: block - version for source, (version, _) in available.items()}
            timely = {source: observations[source] for source, age in ages.items()
                      if age <= timing.deadline_age_blocks}
            local = {ap: observations[ap]} if ap in observations else {}
            ages_seen.extend(age for source, age in ages.items() if source != ap)
            estimates = (
                solver.estimate(ap, local),
                solver.estimate(ap, observations),
                solver.estimate(ap, timely),
                solver.estimate(ap, observations, ages, rho),
            )
            for name, estimate in zip(names[1:], estimates):
                per_method[name].append(estimate)
            if ap in ages and scenario.mask[ap].any():
                selected = scenario.mask[ap]
                denom = scenario.config.antennas * scenario.channel.gain[ap, selected].sum()
                error = [float(np.sum(abs(est[:, selected] - channel[ap][:, selected]) ** 2) / denom)
                         for est in (estimates[0], estimates[-1])]
                age_errors.setdefault(ages[ap], []).append(error)
        fresh_neighbors = np.stack([solver.estimate(ap, {source: pilots[source] for source in
                                    (ap, *graph.neighbors[ap])}) for ap in range(aps)])
        estimates = {"Fresh local": fresh_local, synchronous: fresh_neighbors,
                     **{name: np.stack(parts) for name, parts in per_method.items()}}
        power = scenario.config.antennas * scenario.channel.gain[scenario.mask].sum()
        for name, estimate in estimates.items():
            metrics[name].add(estimate, channel)
            trace[name].append(float(np.sum(abs(estimate - channel) ** 2
                                            * scenario.mask[:, None]) / power))
    bits = sum(link.transmitted_bits for link in links.values())
    elapsed = dt * scenario.config.blocks
    latencies = [msg.arrival - msg.generated for msg in message_log if msg.arrival is not None]
    return [{
        "estimator": name, "rho": rho, "doppler_hz": doppler, "coherence_seconds": coherence,
        "neighbor_bits_per_block": (None if name == synchronous
                                    else bits / scenario.config.blocks if name not in names[:2] else 0),
        "neighbor_bps": None if name == synchronous else bits / elapsed if name not in names[:2] else 0,
        "mean_neighbor_age_seconds": (0 if name == synchronous
                                      else float(np.mean(ages_seen) * dt) if ages_seen and name not in names[:2] else None),
        "mean_update_latency_seconds": (float(np.mean(latencies))
                                        if latencies and name in names[2:] else None),
        "updates_per_block": (aps if name in {names[0], synchronous}
                              else update_count / scenario.config.blocks),
        "attempted_neighbor_messages": (None if name == synchronous
                                        else len(message_log) if name in names[2:] else 0),
        "arrived_by_end": (None if name == synchronous else
                           sum(msg.usable_at((scenario.config.blocks - 1) * dt) for msg in message_log)
                           if name in names[2:] else 0),
        "nmse_over_time": trace[name],
        "age_bins": [{"age_seconds": age * dt, "samples": len(errors),
                      "local_nmse": float(np.mean(errors, axis=0)[0]),
                      "predicted_nmse": float(np.mean(errors, axis=0)[1])}
                     for age, errors in sorted(age_errors.items())] if name == names[-1] else None,
        **metric.report(),
    } for name, metric in metrics.items()]


def asynchronous_sweep(spec: dict) -> list[dict]:
    """Compare update rates, Doppler, fibre delay and reliability."""
    cfg = ScenarioConfig.from_dict(spec.get("scenario", {"propagation": {"ap_correlation": .7}}))
    timing = AsyncConfig(**spec.get("timing", {}))
    dynamics = TemporalConfig(**spec.get("temporal", {}))
    link = LinkConfig(**spec.get("link", {"length_km": 50}))
    options = spec.get("quantization")
    quantization = None if options is None else Quantization(**options)
    rows = []
    for axis, values in spec.get("sweeps", {"velocity_mps": [0, 3, 10, 25]}).items():
        for value in values:
            changes = {axis: value}
            if all(axis not in vars(obj) for obj in (timing, dynamics, link)):
                raise ValueError(f"unknown asynchronous sweep {axis!r}")
            current_timing, current_dynamics, current_link = (
                replace(obj, **changes) if axis in vars(obj) else obj for obj in (timing, dynamics, link)
            )
            for seed in spec.get("seeds", [42]):
                scenario = cfg.build(seed)
                rows.extend({
                    "sweep": axis, "value": str(value) if isinstance(value, list) else value,
                    "seed": seed, "scenario": asdict(cfg), "timing": asdict(current_timing),
                    "temporal": asdict(current_dynamics), "link": asdict(current_link),
                    "quantization": asdict(quantization) if quantization else None, **row,
                } for row in run_async(scenario, current_timing, current_dynamics, current_link,
                                       seed, quantization))
    return rows
