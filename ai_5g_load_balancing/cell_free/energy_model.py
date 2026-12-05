"""Model-based energy accounting and exhaustive resource search."""

from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np

from .benchmark import _watts
from .fronthaul import LinkConfig, Quantization
from .scenarios import Scenario, ScenarioConfig
from .transport_experiment import run_transport


@dataclass(frozen=True)
class EnergyConfig:
    bandwidth_hz: float = 20e6
    receiver_w_per_antenna: float = .2
    processor_j_per_complex_mac: float = 1e-10
    fronthaul_j_per_bit: float = 2e-9
    transceiver_w_per_ap: float = .6
    static_w: float = 2
    idle_ap_w: float = .05
    optical_processor_w: float = 0

    def account(self, scenario: Scenario, *, active_aps: int, macs: int,
                transmitted_bits: float, sum_se: float) -> dict:
        """Return joules per coherence block and a rate-based bits/J proxy."""
        values = tuple(vars(self).values()) + (transmitted_bits, sum_se, macs, active_aps)
        if not np.all(np.isfinite(values)) or min(values) < 0 or self.bandwidth_hz == 0:
            raise ValueError("energy inputs must be finite and nonnegative, with positive bandwidth")
        cfg = scenario.config
        aps, users = scenario.mask.shape
        if active_aps > aps:
            raise ValueError("active APs cannot exceed deployed APs")
        duration = cfg.block_seconds
        symbol = duration / cfg.coherence_symbols
        data_symbols = cfg.coherence_symbols - cfg.pilots
        joules = {
            "ue_pilots": users * _watts(cfg.pilot_power_dbm) * cfg.pilots * symbol,
            "ue_data": users * _watts(cfg.data_power_dbm) * data_symbols * symbol,
            "ap_receivers": active_aps * cfg.antennas * self.receiver_w_per_antenna * duration,
            "digital_processors": macs * self.processor_j_per_complex_mac,
            "dynamic_fronthaul": transmitted_bits * self.fronthaul_j_per_bit,
            "optical_transceivers": active_aps * self.transceiver_w_per_ap * duration,
            "static_infrastructure": (self.static_w + (aps - active_aps) * self.idle_ap_w) * duration,
            "optical_processing": self.optical_processor_w * duration,
        }
        energy = sum(joules.values())
        if energy <= 0:
            raise ValueError("the energy model must allocate a positive energy budget")
        bits = sum_se * self.bandwidth_hz * duration
        return {
            "energy_joules_per_block": energy, "energy_components_joules": joules,
            "achievable_information_bits_per_block": bits, "energy_efficiency_bits_j": bits / energy,
            "active_aps": active_aps, "complex_macs_per_block": macs,
        }


def pareto_mask(costs: np.ndarray) -> np.ndarray:
    """Keep candidates for which no other candidate improves one cost without worsening another."""
    if costs.ndim != 2 or not np.all(np.isfinite(costs)):
        raise ValueError("Pareto costs must be a finite two-dimensional array")
    return np.array([not np.any(np.all(costs <= cost, axis=1) & np.any(costs < cost, axis=1))
                     for cost in costs], dtype=bool)


def energy_sweep(spec: dict) -> list[dict]:
    """Evaluate equal-length paired traces for an exhaustive pilot/cluster/ADC grid."""
    cfg = ScenarioConfig.from_dict(spec.get("scenario", {}))
    physical = EnergyConfig(**spec.get("energy", {}))
    link = LinkConfig(**spec.get("link", {"capacity_bps": 50e6}))
    axes = spec.get("grid", {"pilot_power_dbm": [0, 10, 20], "cluster_size": [1, 3, 5],
                             "bits": [2, 6, 12]})
    candidate_rows = []
    for index, values in enumerate(product(*axes.values())):
        options = dict(zip(axes, values))
        quant = Quantization(options.pop("bits", 8))
        settings = replace(cfg, **options)
        for seed in spec.get("seeds", [42]):
            scenario = settings.build(seed)
            row = run_transport(scenario, "local_csi", link, quant, seed, spec.get("data_component_bits", 12))
            active_aps = int(scenario.mask.any(axis=1).sum())
            associations = int(scenario.mask.sum())
            # One local matrix-vector filter per association and one MR dot
            # product per associated UE on each data symbol at the processor.
            macs = associations * (settings.antennas ** 2 + settings.antennas *
                                   (settings.coherence_symbols - settings.pilots))
            candidate_rows.append({
                "candidate": index, "seed": seed, "scenario": asdict(settings),
                "pilot_power_dbm": settings.pilot_power_dbm, "cluster_size": settings.cluster_size,
                "pilot_symbols": settings.pilots, "bits": quant.bits, "link": asdict(link), **row,
                "energy_model": asdict(physical),
                **physical.account(scenario, active_aps=active_aps, macs=macs,
                                   transmitted_bits=row["bits_per_update"],
                                   sum_se=sum(row["per_ue_se_bps_hz"])),
            })
    grouped = {index: [row for row in candidate_rows if row["candidate"] == index]
               for index in dict.fromkeys(row["candidate"] for row in candidate_rows)}
    if not grouped:
        return []
    costs = np.asarray([
        [np.mean([row[key] for row in group])
         for key in ("network_nmse", "energy_joules_per_block", "bits_per_update", "energy_efficiency_bits_j")]
        for group in grouped.values()
    ])
    accuracy_energy = pareto_mask(costs[:, [0, 1]])
    accuracy_bits = pareto_mask(costs[:, [0, 2]])
    tradeoff = pareto_mask(costs * [1, 1, 1, -1])
    for row in candidate_rows:
        i = row["candidate"]
        row["pareto_accuracy_energy"] = bool(accuracy_energy[i])
        row["pareto_accuracy_communication"] = bool(accuracy_bits[i])
        row["pareto_joint_objectives"] = bool(tradeoff[i])
    return candidate_rows
