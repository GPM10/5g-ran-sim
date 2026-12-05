"""Scalable deployment and separable Gaussian propagation models."""

from dataclasses import dataclass, replace
from math import ceil, sqrt

import numpy as np

from ..topology import BaseStationSpec, TopologySpec, UserSeed, reference_topology_spec
from .phy import complex_normal, large_scale_gain


@dataclass(frozen=True)
class Deployment:
    layout: str = "grid"
    access_points: int = 5
    users: int = 8
    area_m: int = 100
    antenna_height_m: float = 10
    hotspot_width_m: float = 12

    def build(self, rng: np.random.Generator) -> TopologySpec:
        """Create geometry in metres using the legacy simulator's schema."""
        if min(self.access_points, self.users, self.area_m) < 1:
            raise ValueError("deployment dimensions must be positive")
        if self.antenna_height_m < 0 or self.hotspot_width_m <= 0:
            raise ValueError("invalid antenna height or hotspot width")
        if self.layout == "legacy":
            topology = reference_topology_spec(self.users, self.area_m)
            if self.access_points > len(topology.base_stations):
                raise ValueError("legacy layout supports up to five APs")
            return replace(topology, base_stations=[
                replace(ap, x=ap.x * self.area_m / 100, y=ap.y * self.area_m / 100,
                        height_m=self.antenna_height_m)
                for ap in topology.base_stations[:self.access_points]
            ])
        if self.layout == "grid":
            columns = ceil(sqrt(self.access_points))
            rows = ceil(self.access_points / columns)
            index = np.arange(self.access_points)
            xy = self.area_m * np.column_stack(((index % columns + .5) / columns,
                                               (index // columns + .5) / rows))
        elif self.layout in {"uniform", "hotspot"}:
            xy = rng.uniform(0, self.area_m, (self.access_points, 2))
        else:
            raise ValueError(f"unknown deployment {self.layout!r}")
        if self.layout == "hotspot":
            centers = self.area_m * np.array([[.3, .7], [.7, .3]])
            users = centers[rng.integers(len(centers), size=self.users)]
            users = np.clip(users + rng.normal(0, self.hotspot_width_m, users.shape), 0, self.area_m)
        else:
            users = rng.uniform(0, self.area_m, (self.users, 2))
        return TopologySpec(
            [BaseStationSpec(i, x, y, height_m=self.antenna_height_m) for i, (x, y) in enumerate(xy)],
            self.users, self.area_m, [UserSeed(x, y) for x, y in users],
        )


def covariance_root(matrix: np.ndarray) -> np.ndarray:
    """Validate a Hermitian PSD covariance and return its Hermitian square root."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("covariance must be a nonempty square matrix")
    if not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix.conj().T, atol=0, rtol=1e-10):
        raise ValueError("covariance must be finite and Hermitian")
    values, vectors = np.linalg.eigh(matrix)
    if values.min() < -1e-10 * np.max(abs(values)):
        raise ValueError("covariance must be positive semidefinite")
    return (vectors * np.sqrt(values.clip(min=0))) @ vectors.conj().T


@dataclass(frozen=True)
class Propagation:
    frequency_ghz: float = 3.5
    los_exponent: float = 2.2
    nlos_exponent: float = 3.0
    los_probability: float = 0.0
    shadow_std_db: float = 0.0
    rician_k: float = 0.0
    antenna_correlation: float = 0.0
    ap_correlation: float = 0.0
    ap_decorrelation_m: float | None = None

    def build(self, topology: TopologySpec, antennas: int, rng: np.random.Generator) -> "ChannelModel":
        numbers = tuple(value for value in vars(self).values() if value is not None)
        if not np.all(np.isfinite(numbers)) or min(self.frequency_ghz, self.los_exponent,
                                                   self.nlos_exponent, antennas) <= 0:
            raise ValueError("invalid frequency, path-loss exponent or antenna count")
        if not 0 <= self.los_probability <= 1 or min(self.shadow_std_db, self.rician_k) < 0:
            raise ValueError("invalid LOS, shadow fading or Rician parameter")
        if not 0 <= self.ap_correlation < 1 or not 0 <= self.antenna_correlation < 1:
            raise ValueError("spatial correlations must be in [0, 1)")
        if self.ap_decorrelation_m is not None and self.ap_decorrelation_m <= 0:
            raise ValueError("AP decorrelation distance must be positive")
        gain_nlos = large_scale_gain(topology, self.frequency_ghz, self.nlos_exponent)
        los = rng.random(gain_nlos.shape) < self.los_probability
        gain_los = large_scale_gain(topology, self.frequency_ghz, self.los_exponent)
        gain = np.where(los, gain_los, gain_nlos)
        gain *= 10 ** (rng.normal(0, self.shadow_std_db, gain.shape) / 10)
        if not np.all(np.isfinite(gain) & (gain > 0)):
            raise ValueError("propagation must produce finite positive gain")
        scatter = gain / (1 + self.rician_k * los)
        phase = rng.uniform(-np.pi, np.pi, (gain.shape[0], antennas, gain.shape[1]))
        mean = np.sqrt(np.maximum(gain - scatter, 0))[:, None, :] * np.exp(1j * phase)
        indices = np.arange(antennas)
        array = self.antenna_correlation ** abs(indices[:, None] - indices)
        # Equicorrelation models one shared scattering component across APs.
        aps = (1 - self.ap_correlation) * np.eye(gain.shape[0]) + self.ap_correlation
        if self.ap_decorrelation_m is not None:
            xy = np.array([(ap.x, ap.y) for ap in topology.base_stations])
            distance = np.linalg.norm(xy[:, None] - xy, axis=-1)
            aps *= np.exp(-distance / self.ap_decorrelation_m)
        return ChannelModel(gain, scatter, mean, array, aps, covariance_root(array),
                            covariance_root(aps))


@dataclass(frozen=True)
class ChannelModel:
    gain: np.ndarray
    scatter: np.ndarray
    mean: np.ndarray
    array_correlation: np.ndarray
    ap_correlation: np.ndarray
    array_root: np.ndarray
    ap_root: np.ndarray

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Sample independent UE channels with separate AP and array correlation."""
        draws = complex_normal(rng, self.mean.shape)
        draws = np.einsum("la,mn,ank->lmk", self.ap_root, self.array_root, draws, optimize=True)
        return self.mean + np.sqrt(self.scatter[:, None, :]) * draws

    def covariance(self, user: int) -> np.ndarray:
        """Return full covariance in AP-major, antenna-minor order for one UE."""
        ap_scale = np.sqrt(self.scatter[:, user])
        return np.kron(self.ap_correlation * ap_scale[:, None] * ap_scale, self.array_correlation)
