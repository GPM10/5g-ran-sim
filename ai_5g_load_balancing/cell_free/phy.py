"""Independent Rayleigh channels, pilot estimators, and uplink combining."""

import numpy as np

from ..topology import TopologySpec, topology_user_positions


def large_scale_gain(topology: TopologySpec, frequency_ghz, path_loss_exponent):
    """Return linear power gains indexed by AP and UE using a 1 m reference."""
    aps = [(ap.x, ap.y, ap.z + ap.height_m) for ap in topology.base_stations]
    users = [(ue.x, ue.y, ue.z) for ue in topology_user_positions(topology)]
    if not aps or not users:
        raise ValueError("the topology must contain at least one AP and one UE")
    offsets = np.asarray(aps)[:, None, :] - np.asarray(users)[None, :, :]
    distance_m = np.maximum(np.linalg.norm(offsets, axis=-1), 1.0)
    reference_gain = (299_792_458 / (4 * np.pi * frequency_ghz * 1e9)) ** 2
    return reference_gain * distance_m ** -path_loss_exponent


def strongest_ap_mask(gain, count):
    """Select the strongest APs independently for each UE."""
    ranking = np.argsort(-gain, axis=0, kind="stable")
    mask = np.zeros_like(gain, dtype=bool)
    np.put_along_axis(mask, ranking[:count], True, axis=0)
    return mask


def complex_normal(rng, shape):
    """Sample circular complex Gaussian noise with unit mean power."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def pilot_observations(channel, assignment, pilot_energy, noise):
    """Return matched-filter pilot observations indexed by AP, antenna and pilot.

    The pilot basis is orthonormal. Reusing a pilot sums all UE channels
    assigned to it before the receiver adds its projected noise.
    """
    basis_indices = np.arange(noise.shape[-1])
    membership = (assignment[:, None] == basis_indices).astype(float)
    return np.sqrt(pilot_energy) * (channel @ membership) + noise


def pilot_estimator_weights(gain, assignment, pilot_energy, noise_power):
    """Return LS and LMMSE weights and their per-coefficient MSE by AP and UE."""
    pilot_groups = assignment[:, None] == assignment[None, :]
    group_gain = gain @ pilot_groups
    ls_weight = 1 / np.sqrt(pilot_energy)
    lmmse_weight = (
        np.sqrt(pilot_energy) * gain / (pilot_energy * group_gain + noise_power)
    )
    interfering_gain = gain @ (pilot_groups & ~np.eye(len(assignment), dtype=bool))
    ls_mse = interfering_gain + noise_power / pilot_energy
    lmmse_mse = gain * ls_mse / (group_gain + noise_power / pilot_energy)
    return (ls_weight, ls_mse), (lmmse_weight, lmmse_mse)


def maximum_ratio_response(estimate, channel, ap_mask):
    """Return combined channel amplitudes and combiner energy for each UE."""
    weights = (estimate * ap_mask[:, None, :]).conj()
    effective_channel = np.einsum("amk,amj->kj", weights, channel)
    weight_energy = np.sum(np.abs(weights) ** 2, axis=(0, 1))
    return effective_channel, weight_energy
