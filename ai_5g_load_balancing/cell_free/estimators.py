"""Local and joint linear Gaussian estimators with reusable linear solves."""

from dataclasses import dataclass

import numpy as np

from .channel_models import ChannelModel


def gaussian_weights(prior: np.ndarray, observation: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Return R Cᴴ (C R Cᴴ + N)⁻¹ without explicit inversion."""
    cross = prior @ observation.conj().T
    covariance = observation @ cross + noise
    return np.linalg.solve(covariance, cross.conj().T).conj().T


@dataclass(frozen=True)
class LocalLmmse:
    mean: np.ndarray
    pilot_mean: np.ndarray
    weights: np.ndarray
    assignment: np.ndarray
    mse: np.ndarray

    def estimate(self, observations: np.ndarray) -> np.ndarray:
        centered = observations[..., self.assignment] - self.pilot_mean
        return self.mean + np.einsum("lkmn,lnk->lmk", self.weights, centered)


def local_lmmse(model: ChannelModel, assignment: np.ndarray, energy: float, noise: float) -> LocalLmmse:
    """Precompute per-AP, per-UE filters and mean per-antenna MSE."""
    equal_pilot = assignment[:, None] == assignment
    scale = np.sqrt(energy)
    eigenvalues, vectors = np.linalg.eigh(model.array_correlation)
    variance = model.scatter[..., None] * eigenvalues
    group = (model.scatter @ equal_pilot)[..., None] * eigenvalues
    denom = energy * group + noise
    diagonal = scale * variance / denom
    weights = np.einsum("mi,lki,ni->lkmn", vectors, diagonal, vectors.conj())
    mse = np.mean(variance * (1 - energy * variance / denom), axis=-1)
    return LocalLmmse(model.mean, scale * (model.mean @ equal_pilot), weights, assignment, mse)
