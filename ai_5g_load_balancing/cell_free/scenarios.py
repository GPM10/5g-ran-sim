"""Paired pilot traces and metrics for research experiments."""

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from ..topology import TopologySpec, topology_user_positions
from .benchmark import CombiningStatistics, _watts
from .channel_models import ChannelModel, Deployment, Propagation
from .clustering import cluster_mask
from .estimators import LocalLmmse, local_lmmse
from .phy import complex_normal, maximum_ratio_response, pilot_observations
from .pilot_assignment import assign_pilots


@dataclass(frozen=True)
class ScenarioConfig:
    deployment: Deployment = field(default_factory=Deployment)
    propagation: Propagation = field(default_factory=Propagation)
    antennas: int = 4
    pilots: int = 4
    pilot_policy: str = "round_robin"
    clustering: str = "strongest"
    cluster_size: int = 3
    threshold_db: float = 6
    blocks: int = 128
    coherence_symbols: int = 200
    block_seconds: float = .001
    pilot_power_dbm: float = 20
    data_power_dbm: float = 20
    noise_power_dbm: float = -94

    @classmethod
    def from_dict(cls, spec: dict) -> "ScenarioConfig":
        spec = dict(spec)
        return cls(deployment=Deployment(**spec.pop("deployment", {})),
                   propagation=Propagation(**spec.pop("propagation", {})), **spec)

    def build(self, seed: int) -> "Scenario":
        if not 1 <= self.pilots < self.coherence_symbols or min(self.antennas, self.blocks) < 1:
            raise ValueError("invalid pilot, coherence, antenna or block count")
        if not np.isfinite(self.block_seconds) or self.block_seconds <= 0:
            raise ValueError("block duration must be finite and positive")
        geometry, propagation, allocation, trace = np.random.SeedSequence(seed).spawn(4)
        topology = self.deployment.build(np.random.default_rng(geometry))
        channel = self.propagation.build(topology, self.antennas, np.random.default_rng(propagation))
        mask = cluster_mask(channel.gain, self.clustering, self.cluster_size, self.threshold_db)
        assignment = assign_pilots(channel.gain, self.pilots, self.pilot_policy,
                                   np.random.default_rng(allocation))
        energy, noise = self.pilots * _watts(self.pilot_power_dbm), _watts(self.noise_power_dbm)
        noise_ratio = noise / _watts(self.data_power_dbm)
        if not np.isfinite(energy) or not 0 < noise_ratio < float("inf"):
            raise ValueError("pilot energy and noise ratio must be finite and positive")
        return Scenario(self, topology, channel, mask, assignment, energy, noise, noise_ratio,
                        trace, local_lmmse(channel, assignment, energy, noise))


@dataclass(frozen=True)
class Scenario:
    config: ScenarioConfig
    topology: TopologySpec
    channel: ChannelModel
    mask: np.ndarray
    assignment: np.ndarray
    pilot_energy: float
    noise: float
    noise_ratio: float
    trace_seed: np.random.SeedSequence
    local: LocalLmmse

    def trace(self, rho: float = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield paired stationary channel draws and local pilot observations."""
        if not np.isfinite(rho) or abs(rho) > 1:
            raise ValueError("temporal correlation must be in [-1, 1]")
        channel_seed, noise_seed = np.random.SeedSequence(
            self.trace_seed.entropy, spawn_key=self.trace_seed.spawn_key,
        ).spawn(2)
        channel_rng, noise_rng = map(np.random.default_rng, (channel_seed, noise_seed))
        previous = None
        noise_shape = (*self.channel.mean.shape[:2], self.config.pilots)
        for _ in range(self.config.blocks):
            channel = self.channel.sample(channel_rng)
            if previous is not None and rho:
                mean = self.channel.mean
                channel = mean + rho * (previous - mean) + np.sqrt(1 - rho ** 2) * (channel - mean)
            previous = channel
            noise = np.sqrt(self.noise) * complex_normal(noise_rng, noise_shape)
            yield channel, pilot_observations(channel, self.assignment, self.pilot_energy, noise)

    def geometry(self) -> dict:
        return {
            "ap_xy": [[ap.x, ap.y] for ap in self.topology.base_stations],
            "ue_xy": [[ue.x, ue.y] for ue in topology_user_positions(self.topology)],
            "mask": self.mask.tolist(),
            "pilot_assignment": self.assignment.tolist(),
        }


class CsiMetrics:
    """Track selected-link NMSE and the uplink use-and-then-forget bound."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.error = np.zeros_like(scenario.channel.gain)
        self.stats = CombiningStatistics(scenario.mask.shape[1])
        self.blocks = 0

    def add(self, estimate: np.ndarray, channel: np.ndarray) -> None:
        self.error += np.mean(abs(estimate - channel) ** 2, axis=1)
        self.stats.add(*maximum_ratio_response(estimate, channel, self.scenario.mask))
        self.blocks += 1

    def report(self) -> dict:
        scenario = self.scenario
        mask = scenario.mask
        error = self.error * mask / self.blocks
        power = scenario.channel.gain * mask
        missed_power = scenario.channel.gain[~mask].sum()
        fraction = 1 - scenario.config.pilots / scenario.config.coherence_symbols
        se = self.stats.spectral_efficiency(self.blocks, fraction, scenario.noise_ratio)
        ap_nmse = [float(e / p) if p else None for e, p in zip(error.sum(axis=1), power.sum(axis=1))]
        return {
            "nmse": float(error.sum() / power.sum()),
            "network_nmse": float((error.sum() + missed_power) / scenario.channel.gain.sum()),
            "per_ap_nmse": ap_nmse,
            "per_ue_nmse": (error.sum(axis=0) / power.sum(axis=0)).tolist(),
            "mean_se_bps_hz": float(np.mean(se)),
            "median_se_bps_hz": float(np.median(se)),
            "p05_se_bps_hz": float(np.percentile(se, 5)),
            "per_ue_se_bps_hz": se.tolist(),
            "samples": self.blocks,
        }


def wireless_sweep(spec: dict) -> list[dict]:
    """Compare deployments, propagation and allocation on paired traces."""
    from dataclasses import asdict, replace

    base = ScenarioConfig.from_dict(spec.get("scenario", {}))
    rows = []
    for axis, values in spec.get("sweeps", {"pilots": [2, 4, 8]}).items():
        for value in values:
            target, separator, attribute = axis.partition(".")
            config = (replace(base, **{target: replace(getattr(base, target), **{attribute: value})})
                      if separator else replace(base, **{axis: value}))
            for seed in spec.get("seeds", [42]):
                scenario = config.build(seed)
                ls, lmmse = CsiMetrics(scenario), CsiMetrics(scenario)
                for channel, pilots in scenario.trace():
                    ls.add(pilots[..., scenario.assignment] / np.sqrt(scenario.pilot_energy), channel)
                    lmmse.add(scenario.local.estimate(pilots), channel)
                for name, metrics in (("LS", ls), ("LMMSE", lmmse)):
                    rows.append({
                        "sweep": axis, "value": value, "seed": seed, "estimator": name,
                        "scenario": asdict(config), "geometry": scenario.geometry(), **metrics.report(),
                    })
    return rows
