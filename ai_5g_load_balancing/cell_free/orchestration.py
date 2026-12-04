"""Coarse-timescale CSI resource choices from advertised fronthaul telemetry."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from .benchmark import _watts
from .clustering import cluster_mask
from .fronthaul import LinkConfig, Quantization
from .phy import large_scale_gain, pilot_estimator_weights
from .scenarios import ScenarioConfig
from .transport_experiment import run_transport


@dataclass(frozen=True)
class ResourceAction:
    cluster_size: int
    bits: int
    pilot_power_dbm: float


def proxy_score(action: ResourceAction, config: ScenarioConfig, gain: np.ndarray,
                assignment: np.ndarray, link: LinkConfig, data_bits: int) -> float:
    """Score a feasible action using nominal gains and link capacity advertised for this window."""
    mask = cluster_mask(gain, "strongest", action.cluster_size)
    bits = 2 * config.antennas * (action.bits * mask.sum(axis=1)
                                  + data_bits * (config.coherence_symbols - config.pilots))
    payload = bits + 64 + 2 * link.protocol_bits
    latency = payload / link.capacity_bps + link.propagation_seconds + 2 * (
        link.processing_seconds + link.jitter_seconds)
    serves = (mask.any(axis=1) & (latency <= config.block_seconds)) if link.available else np.zeros(len(mask))
    _, (_, mse) = pilot_estimator_weights(
        gain, assignment, config.pilots * _watts(action.pilot_power_dbm), _watts(config.noise_power_dbm),
    )
    nominal_quality = np.maximum(gain - mse, 0) * (1 - 2.0 ** (-2 * action.bits))
    service_quality = (nominal_quality * mask * serves[:, None]).sum(axis=0) / gain.sum(axis=0)
    pilot_cost = _watts(action.pilot_power_dbm)
    return float((1 - link.loss_probability) ** 2 * service_quality.mean() - .02 * pilot_cost)


def orchestration_sweep(spec: dict) -> list[dict]:
    """Compare fixed and adaptive actions on matched, independent telemetry windows."""
    config = ScenarioConfig.from_dict(spec.get("scenario", {}))
    base = LinkConfig(**spec.get("link", {}))
    action_specs = spec.get("actions", [
        {"cluster_size": 1, "bits": 4, "pilot_power_dbm": 10},
        {"cluster_size": 3, "bits": 8, "pilot_power_dbm": 20},
        {"cluster_size": 5, "bits": 12, "pilot_power_dbm": 20},
    ])
    actions = [ResourceAction(**entry) for entry in action_specs]
    if not actions:
        raise ValueError("orchestration requires at least one resource action")
    for action in actions:
        Quantization(action.bits)
        if not 1 <= action.cluster_size <= config.deployment.access_points:
            raise ValueError("resource action exceeds the available AP count")
    data_bits = spec.get("data_component_bits", 12)
    rows = []
    for window, overrides in enumerate(spec.get("windows", [
        {"capacity_bps": 50e6}, {"capacity_bps": 20e6}, {"capacity_bps": 1e9},
    ])):
        link = replace(base, **overrides)
        for seed in spec.get("seeds", [42]):
            draw_seed = int(np.random.SeedSequence([seed, window]).generate_state(1)[0])
            nominal = config.build(draw_seed)
            gain = large_scale_gain(nominal.topology, config.propagation.frequency_ghz, 3.0)
            scores = [proxy_score(action, config, gain, nominal.assignment, link, data_bits) for action in actions]
            heuristic = next((i for i in range(len(actions) - 1, -1, -1) if scores[i] > 0),
                             int(np.argmin([action.cluster_size for action in actions])))
            for name, index in (("Fixed", min(1, len(actions) - 1)), ("Threshold heuristic", heuristic),
                                ("Greedy nominal score", int(np.argmax(scores)))):
                action = actions[index]
                chosen = replace(config, clustering="strongest", cluster_size=action.cluster_size,
                                 pilot_power_dbm=action.pilot_power_dbm).build(draw_seed)
                rows.append({
                    "sweep": "telemetry_window", "value": window, "seed": seed, "policy": name,
                    "scenario_seed": draw_seed, "action": asdict(action), "proxy_score": scores[index],
                    "scenario": asdict(chosen.config), "link": asdict(link),
                    **run_transport(chosen, "local_csi", link,
                                                         Quantization(action.bits), draw_seed, data_bits),
                })
    return rows
