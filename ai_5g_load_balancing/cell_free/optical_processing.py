"""Passive coherent optical projection followed by digital CSI estimation."""

from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np

from .estimators import gaussian_weights
from .fronthaul import Quantization
from .phy import complex_normal
from .scenarios import CsiMetrics, Scenario, ScenarioConfig


@dataclass(frozen=True)
class OpticalConfig:
    rank: int | None = None
    noise_to_wireless_ratio: float = 0
    insertion_loss_db: float = 0
    coefficient_bits: int | None = None
    phase_std_rad: float = 0
    calibrated: bool = True
    processing_seconds: float = 0
    adc_bits: int = 12

    def transform(self, aps: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Return the physical field transfer and the transfer assumed by the decoder."""
        rank = aps if self.rank is None else self.rank
        if not isinstance(rank, int) or not 1 <= rank <= aps:
            raise ValueError("optical rank must be between one and the AP count")
        for value in (self.noise_to_wireless_ratio, self.insertion_loss_db, self.phase_std_rad,
                      self.processing_seconds):
            if not np.isfinite(value) or value < 0:
                raise ValueError("optical impairments must be finite and nonnegative")
        if not isinstance(self.adc_bits, int) or not 1 <= self.adc_bits <= 16:
            raise ValueError("ADC resolution must be an integer from 1 to 16")
        x = np.arange(aps) + .5
        basis = np.cos(np.pi / aps * np.arange(rank)[:, None] * x) * np.sqrt(2 / aps)
        basis[0] /= np.sqrt(2)
        if self.coefficient_bits is not None:
            if not isinstance(self.coefficient_bits, int) or not 2 <= self.coefficient_bits <= 16:
                raise ValueError("coefficient resolution must be an integer from 2 to 16")
            levels = (1 << (self.coefficient_bits - 1)) - 1
            basis = np.round(basis * levels) / levels
            norm = np.linalg.norm(basis, ord=2)
            if not norm or np.linalg.matrix_rank(basis) != rank:
                raise ValueError("coefficient precision cannot realise the requested rank")
            basis /= max(norm, 1)
        nominal = 10 ** (-self.insertion_loss_db / 20) * basis
        physical = nominal * np.exp(1j * rng.normal(0, self.phase_std_rad, aps))
        return physical, physical if self.calibrated else nominal


class OpticalEstimator:
    """Precompute the digital Gaussian estimator for every pilot-sharing group."""

    def __init__(self, scenario: Scenario, transform: np.ndarray, optical_noise: float):
        antennas = scenario.config.antennas
        self.shape = scenario.channel.mean.shape
        self.mean = scenario.channel.mean
        self.transfer = np.kron(transform, np.eye(antennas))
        noise = scenario.noise * self.transfer @ self.transfer.conj().T
        noise += optical_noise * np.eye(len(noise))
        self.filters = []
        for pilot in range(scenario.config.pilots):
            users = np.flatnonzero(scenario.assignment == pilot)
            if not len(users):
                continue
            covariances = [scenario.channel.covariance(user) for user in users]
            dimension = covariances[0].shape[0]
            covariance = np.zeros((dimension * len(users), dimension * len(users)))
            for index, value in enumerate(covariances):
                start = index * dimension
                covariance[start:start + dimension, start:start + dimension] = value
            measurement = np.tile(np.sqrt(scenario.pilot_energy) * self.transfer, (1, len(users)))
            weights = gaussian_weights(covariance, measurement, noise)
            center = self.transfer @ (np.sqrt(scenario.pilot_energy) * self.mean[..., users].sum(axis=-1)).ravel()
            self.filters.append((pilot, users, weights, center))

    def estimate(self, signal: np.ndarray) -> np.ndarray:
        result = self.mean.copy()
        for pilot, users, weights, center in self.filters:
            centered = signal[..., pilot].ravel() - center
            correction = (weights @ centered).reshape(len(users), *self.shape[:2]).transpose(1, 2, 0)
            result[..., users] += correction
        return result


def run_optical(scenario: Scenario, optical: OpticalConfig, seed: int) -> list[dict]:
    """Compare raw digital, local, optical and hybrid processing on identical pilots."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 6]))
    aps, antennas, _ = scenario.channel.mean.shape
    optical_noise = scenario.noise * optical.noise_to_wireless_ratio
    transfer, assumed = optical.transform(aps, rng)
    optical_estimator = OpticalEstimator(scenario, assumed, optical_noise)
    digital_estimator = OpticalEstimator(scenario, np.eye(aps), 0)
    names = ("Ideal raw pilots", "Quantized digital pilots", "Local LMMSE",
             "Optical projection", "Hybrid optical + ADC")
    metrics = {name: CsiMetrics(scenario) for name in names}
    transport = dict.fromkeys(names, 0)
    inference = dict.fromkeys(names, 0.0)
    quantizer = Quantization(optical.adc_bits)
    rank = len(transfer)
    for channel, pilots in scenario.trace():
        projection = np.einsum("rl,lmp->rmp", transfer, pilots)
        projection += np.sqrt(optical_noise) * complex_normal(rng, projection.shape)
        digital = [quantizer.encode(values) for values in pilots]
        hybrid = quantizer.encode(projection)
        transport[names[1]] += sum(packet.bit_count for packet in digital)
        transport[names[-1]] += hybrid.bit_count
        for name, estimator, signal in (
            (names[0], digital_estimator.estimate, pilots),
            (names[1], digital_estimator.estimate, np.stack([packet.decode() for packet in digital])),
            (names[2], scenario.local.estimate, pilots),
            (names[3], optical_estimator.estimate, projection),
            (names[4], optical_estimator.estimate, hybrid.decode()),
        ):
            start = perf_counter()
            estimate = estimator(signal)
            inference[name] += perf_counter() - start
            metrics[name].add(estimate, channel)
    dimensions = (aps, aps, 0, rank, rank)
    return [{
        "estimator": name, "pilot_streams": streams * antennas,
        "pilot_output_bits_per_block": transport[name] / scenario.config.blocks if name in {names[1], names[4]} else None,
        "inference_seconds_per_block": inference[name] / scenario.config.blocks,
        "optical_processing_seconds": optical.processing_seconds if name in names[-2:] else 0,
        "optical_complex_macs_per_block": aps * rank * antennas * scenario.config.pilots if name in names[-2:] else 0,
        **metrics[name].report(),
    } for name, streams in zip(names, dimensions)]


def optical_sweep(spec: dict) -> list[dict]:
    """Sweep optical output dimension and impairment parameters."""
    config = ScenarioConfig.from_dict(spec.get("scenario", {"propagation": {"ap_correlation": .65}}))
    optical = OpticalConfig(**spec.get("optical", {}))
    rows = []
    for axis, values in spec.get("sweeps", {"rank": [1, 2, 3, 5]}).items():
        for value in values:
            settings = replace(optical, **{axis: value})
            for seed in spec.get("seeds", [42]):
                scenario = config.build(seed)
                rows.extend({
                    "sweep": axis, "value": value, "seed": seed,
                    "scenario": asdict(config), "optical": asdict(settings), **row,
                } for row in run_optical(scenario, settings, seed))
    return rows
