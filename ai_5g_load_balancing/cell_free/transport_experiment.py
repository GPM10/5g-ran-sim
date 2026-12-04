"""Compare digital wireless/optical processing splits on paired pilot traces."""

from collections import Counter
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from .fronthaul import Link, LinkConfig, Quantization
from .scenarios import CsiMetrics, Scenario, ScenarioConfig


def run_transport(scenario: Scenario, architecture: str, link_config: LinkConfig,
                  quantization: Quantization, seed: int, data_component_bits: int) -> dict:
    """Evaluate quantised pilot or CSI payloads under a per-block delivery deadline.

    The data-plane reservation is a whole-block capacity abstraction. Raw antenna
    or locally combined data payloads occupy the wire and gate usable APs. Their
    quantisation distortion is outside the CSI model.
    """
    if architecture not in {"central_pilots", "local_csi", "local_combined"}:
        raise ValueError(f"unknown digital split {architecture!r}")
    if not isinstance(data_component_bits, int) or data_component_bits < 1:
        raise ValueError("data component bits must be a positive integer")
    cfg, mask = scenario.config, scenario.mask
    aps, users = mask.shape
    rngs = np.random.SeedSequence(seed).spawn(aps)
    links = [Link(ap, -1, link_config, np.random.default_rng(rngs[ap])) for ap in range(aps)]
    metrics = CsiMetrics(scenario)
    counters = Counter()
    latency, queues = [], []
    sq_error, sq_signal, peak_load = 0.0, 0.0, 0.0
    by_ue = np.zeros(users)
    started = perf_counter()
    for block, (channel, pilots) in enumerate(scenario.trace()):
        now = block * cfg.block_seconds
        deadline = (block + 1) * cfg.block_seconds
        estimate = np.zeros_like(channel)
        received_pilots = np.zeros_like(pilots)
        service = np.zeros(aps, dtype=bool)
        local = None if architecture == "central_pilots" else scenario.local.estimate(pilots)
        for ap, link in enumerate(links):
            selected = mask[ap]
            count = int(selected.sum())
            if not count:
                continue
            width = count if architecture == "local_combined" else cfg.antennas
            data_bits = 2 * width * data_component_bits * (cfg.coherence_symbols - cfg.pilots)
            tx_before = link.transmitted_bits
            if architecture != "local_combined":
                signal = pilots[ap] if architecture == "central_pilots" else local[ap][:, selected]
                packet = quantization.encode(signal)
                recovered = packet.decode()
                sq_error += float(np.sum(abs(signal - recovered) ** 2))
                sq_signal += float(np.sum(abs(signal) ** 2))
                counters["saturated_components"] += packet.saturated
                counters["quantized_components"] += packet.codes.size
                control = link.send(packet.bit_count, now, version=block, expires=deadline)
                counters[f"control_{control.status}"] += 1
                control_usable = control.usable_at(deadline)
                if control.status in {"delivered", "lost"}:
                    counters["control_transmitted_bits"] += control.bits
                    counters["control_metadata_bits"] += packet.metadata_bits + link_config.protocol_bits
                    counters["control_transmitted_messages"] += 1
                if control.arrival is not None:
                    latency.append(control.arrival - now)
                    queues.append(control.queue_seconds)
                    if not control_usable:
                        counters["control_late"] += 1
                if architecture == "central_pilots":
                    received_pilots[ap] = recovered
                else:
                    estimate[ap][:, selected] = recovered
            else:
                control_usable = True
                estimate[ap][:, selected] = local[ap][:, selected]
            data = link.send(data_bits, now, version=block, expires=deadline)
            service[ap] = control_usable and data.usable_at(deadline)
            counters[f"data_{data.status}"] += 1
            counters["served_ap_blocks"] += int(service[ap])
            counters["active_ap_blocks"] += 1
            if data.arrival is not None and not data.usable_at(deadline):
                counters["data_late"] += 1
            delta = link.transmitted_bits - tx_before
            # Share the AP's delivered service budget among its associated users.
            by_ue[selected] += delta / count
            peak_load = max(peak_load, delta / (link_config.capacity_bps * cfg.block_seconds))
        if architecture == "central_pilots":
            estimate = scenario.local.estimate(received_pilots)
        metrics.add(estimate * service[:, None, None], channel)

    duration = cfg.blocks * cfg.block_seconds
    by_ap = [link.transmitted_bits for link in links]
    utilization = [link.utilization(cfg.blocks, cfg.block_seconds) for link in links]
    sent = sum(by_ap)
    return {
        **metrics.report(), "architecture": architecture, "runtime_seconds": perf_counter() - started,
        "bits_per_update": sent / cfg.blocks, "fronthaul_bps": sent / duration,
        "bits_per_ap": by_ap, "attributed_bits_per_ue": by_ue.tolist(),
        "mean_link_utilization": float(np.mean([mean for mean, _ in utilization])),
        "peak_link_utilization": max(peak for _, peak in utilization),
        "offered_peak_block_load": peak_load,
        "mean_control_latency_seconds": float(np.mean(latency)) if latency else None,
        "mean_control_message_bits": (counters["control_transmitted_bits"]
                                      / counters["control_transmitted_messages"]
                                      if counters["control_transmitted_messages"] else None),
        "mean_queue_seconds": float(np.mean(queues)) if queues else None,
        "quantization_nmse": sq_error / sq_signal if sq_signal else None,
        "messages_per_block": sum(v for k, v in counters.items()
                                  if k.split("_")[-1] in {"delivered", "lost", "rejected", "unavailable"})
                              / cfg.blocks,
        "transport_counts": dict(counters),
    }


def transport_sweep(spec: dict) -> list[dict]:
    """Evaluate capacity, length and quantisation with a shared wireless realisation."""
    scenario_config = ScenarioConfig.from_dict(spec.get("scenario", {}))
    link = LinkConfig(**spec.get("link", {}))
    quantization = Quantization(**spec.get("quantization", {}))
    cases = spec.get("sweeps", {"bits": [2, 4, 6, 8, 12, 16],
                               "capacity_bps": [1e7, 5e7, 1e8, 1e9]})
    rows = []
    for axis, values in cases.items():
        for value in values:
            cfg = replace(link, **{axis: value}) if axis in vars(link) else link
            quant = replace(quantization, **{axis: value}) if axis in vars(quantization) else quantization
            if axis not in vars(link) and axis not in vars(quantization):
                raise ValueError(f"unknown fronthaul sweep {axis!r}")
            for seed in spec.get("seeds", [42]):
                scenario = scenario_config.build(seed)
                for architecture in spec.get("architectures", ["central_pilots", "local_csi", "local_combined"]):
                    rows.append({
                        "sweep": axis, "value": value, "seed": seed,
                        "scenario": asdict(scenario_config), "link": asdict(cfg), "quantization": asdict(quant),
                        **run_transport(scenario, architecture, cfg, quant, seed,
                                        spec.get("data_component_bits", 12)),
                    })
    return rows
