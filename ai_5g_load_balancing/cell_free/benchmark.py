"""Reproducible pilot estimation and uplink combining benchmark."""

from dataclasses import asdict, dataclass

import numpy as np

from ..topology import TopologySpec
from .phy import (
    complex_normal,
    large_scale_gain,
    maximum_ratio_response,
    pilot_estimator_weights,
    pilot_observations,
    strongest_ap_mask,
)


@dataclass(frozen=True)
class BenchmarkConfig:
    seed: int = 42
    blocks: int = 512
    antennas_per_ap: int = 4
    coherence_symbols: int = 200
    reuse_pilots: int | None = None
    cluster_size: int = 3
    frequency_ghz: float = 3.5
    path_loss_exponent: float = 3.0
    pilot_power_dbm: float = 20.0
    data_power_dbm: float = 20.0
    noise_power_dbm: float = -94.0


def _watts(dbm):
    return 10.0 ** ((dbm - 30.0) / 10.0)


class CombiningStatistics:
    def __init__(self, users):
        self.desired_response = np.zeros(users, dtype=complex)
        self.received_power = np.zeros(users)
        self.weight_energy = np.zeros(users)

    def add(self, effective_channel, weight_energy):
        self.desired_response += effective_channel.diagonal()
        self.received_power += np.sum(np.abs(effective_channel) ** 2, axis=1)
        self.weight_energy += weight_energy

    def spectral_efficiency(self, blocks, data_fraction, noise_to_signal_power):
        # Use-and-then-forget bound with equal UE data-symbol powers.
        coherent_power = np.abs(self.desired_response / blocks) ** 2
        interference = np.maximum(self.received_power / blocks - coherent_power, 0)
        noise = noise_to_signal_power * self.weight_energy / blocks
        return data_fraction * np.log2(1 + coherent_power / (interference + noise))


def run_benchmark(topology: TopologySpec, config: BenchmarkConfig):
    if config.seed < 0 or config.blocks < 2 or config.antennas_per_ap < 1:
        raise ValueError("use a nonnegative seed, at least two blocks and at least one antenna per AP")
    if config.cluster_size < 1:
        raise ValueError("cluster size must be at least one")
    if not np.all(np.isfinite([
        config.frequency_ghz, config.path_loss_exponent, config.pilot_power_dbm,
        config.data_power_dbm, config.noise_power_dbm,
    ])):
        raise ValueError("frequency, path-loss exponent and power levels must be finite")
    if config.frequency_ghz <= 0 or config.path_loss_exponent <= 0:
        raise ValueError("frequency and path-loss exponent must be positive")

    gain = large_scale_gain(topology, config.frequency_ghz, config.path_loss_exponent)
    if not np.all(np.isfinite(gain) & (gain > 0)):
        raise ValueError("topology must produce finite, positive link gains")
    aps, users = gain.shape
    if config.coherence_symbols <= users:
        raise ValueError("coherence symbols must exceed the UE count for the orthogonal pilot case")
    pilot_counts = {"orthogonal": users}
    if config.reuse_pilots is not None:
        if not 1 <= config.reuse_pilots < users:
            raise ValueError("reuse pilot count must be at least one and less than the UE count")
        pilot_counts["reuse"] = config.reuse_pilots
    elif users > 1:
        pilot_counts["reuse"] = users // 2

    ap_ids = [ap.bs_id for ap in topology.base_stations]
    cluster_sizes = dict.fromkeys((1, min(config.cluster_size, aps), aps))
    masks = {size: strongest_ap_mask(gain, size) for size in cluster_sizes}
    channel_seed, *noise_seeds = np.random.SeedSequence(config.seed).spawn(1 + len(pilot_counts))
    results = []
    for (scenario, pilots), noise_seed in zip(pilot_counts.items(), noise_seeds):
        results.extend(
            _run_pilot_case(scenario, pilots, gain, masks, config, channel_seed, noise_seed)
        )
    return {
        "config": asdict(config),
        "ap_ids": ap_ids,
        "ue_count": users,
        "clusters": {
            size: [[ap_ids[i] for i in np.flatnonzero(column)] for column in mask.T]
            for size, mask in masks.items()
        },
        "results": results,
    }


def _run_pilot_case(scenario, pilots, gain, masks, config, channel_seed, noise_seed):
    aps, users = gain.shape
    assignment = np.arange(users) % pilots
    pilot_energy = pilots * _watts(config.pilot_power_dbm)
    noise_power = _watts(config.noise_power_dbm)
    noise_to_signal = noise_power / _watts(config.data_power_dbm)
    data_fraction = (config.coherence_symbols - pilots) / config.coherence_symbols
    (ls_weight, ls_mse), (lmmse_weight, lmmse_mse) = pilot_estimator_weights(
        gain, assignment, pilot_energy, noise_power
    )
    analytical_mse = {"LS": ls_mse, "LMMSE": lmmse_mse, "perfect CSI": np.zeros_like(gain)}
    squared_errors = {name: np.zeros_like(gain) for name in analytical_mse}
    statistics = {
        (name, size): CombiningStatistics(users)
        for name in analytical_mse
        for size in masks
    }
    channel_rng = np.random.default_rng(channel_seed)
    noise_rng = np.random.default_rng(noise_seed)
    antennas = config.antennas_per_ap
    channel_scale = np.sqrt(gain[:, None, :])
    noise_scale = np.sqrt(noise_power)
    for _ in range(config.blocks):
        channel = channel_scale * complex_normal(channel_rng, (aps, antennas, users))
        noise = noise_scale * complex_normal(noise_rng, (aps, antennas, pilots))
        observations = pilot_observations(channel, assignment, pilot_energy, noise)[..., assignment]
        estimates = {
            "LS": ls_weight * observations,
            "LMMSE": lmmse_weight[:, None, :] * observations,
            "perfect CSI": channel,
        }
        for name, estimate in estimates.items():
            squared_errors[name] += np.sum(np.abs(estimate - channel) ** 2, axis=1)
            for size, mask in masks.items():
                statistics[name, size].add(*maximum_ratio_response(estimate, channel, mask))

    results = []
    for (name, size), stats in statistics.items():
        mask = masks[size]
        expected_channel_power = gain[mask].sum()
        mse = squared_errors[name][mask].sum() / (config.blocks * antennas)
        se = stats.spectral_efficiency(config.blocks, data_fraction, noise_to_signal)
        results.append({
            "pilot_scenario": scenario,
            "pilot_symbols": pilots,
            "pilot_assignment": assignment.tolist(),
            "uplink_data_fraction": data_fraction,
            "estimator": name,
            "aps_per_ue": size,
            "nmse": float(mse / expected_channel_power),
            "analytical_nmse": float(analytical_mse[name][mask].sum() / expected_channel_power),
            "mean_se_bps_hz": float(np.mean(se)),
            "median_se_bps_hz": float(np.median(se)),
            "p05_se_bps_hz": float(np.percentile(se, 5)),
            "per_ue_se_bps_hz": se.tolist(),
        })
    return results
