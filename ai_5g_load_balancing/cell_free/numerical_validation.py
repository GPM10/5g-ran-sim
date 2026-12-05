"""Independent scalar moments and dense Gaussian references for CSI validation."""

import numpy as np

from ..topology import reference_topology_spec, topology_user_positions
from .benchmark import BenchmarkConfig, run_benchmark
from .distributed_csi import JointLmmse
from .optical_processing import OpticalConfig, OpticalEstimator
from .scenarios import Scenario, ScenarioConfig


def _reference_gains(topology, config):
    gains = []
    for ap in topology.base_stations:
        row = []
        for ue in topology_user_positions(topology):
            metres = max(1, ((ap.x - ue.x) ** 2 + (ap.y - ue.y) ** 2
                             + (ap.z + ap.height_m - ue.z) ** 2) ** .5)
            loss_db = 20 * np.log10(4 * np.pi * config.frequency_ghz * 1e9 / 299792458)
            loss_db += 10 * config.path_loss_exponent * np.log10(metres)
            row.append(10 ** (-loss_db / 10))
        gains.append(row)
    return np.asarray(gains)


def _independent_moments(gain, row, cfg):
    pilots = np.array(row["pilot_assignment"])
    energy = row["pilot_symbols"] * 10 ** (cfg.pilot_power_dbm / 10) / 1000
    noise = 10 ** (cfg.noise_power_dbm / 10) / 1000
    noise_ratio = 10 ** ((cfg.noise_power_dbm - cfg.data_power_dbm) / 10)
    antennas = cfg.antennas_per_ap
    error, selected_power = 0.0, 0.0
    rates = []
    for user in range(gain.shape[1]):
        aps = sorted(range(len(gain)), key=lambda ap: -gain[ap, user])[:row["aps_per_ue"]]
        selected = gain[aps]
        own = selected[:, user]
        group = pilots == pilots[user]
        if row["estimator"] == "perfect CSI":
            cross = np.zeros_like(selected)
            cross[:, user] = own
            variance = own
            residual = np.zeros_like(own)
        else:
            observation_power = energy * selected[:, group].sum(axis=1) + noise
            weight = 1 / np.sqrt(energy) if row["estimator"] == "LS" else (
                np.sqrt(energy) * own / observation_power
            )
            weight = np.broadcast_to(weight, own.shape)
            variance = weight ** 2 * observation_power
            cross = weight[:, None] * np.sqrt(energy) * selected * group
            residual = own + variance - 2 * cross[:, user]
        coherent = (antennas * cross.sum(axis=0)) ** 2
        scatter = antennas * np.sum(variance * selected.sum(axis=1))
        noise_term = antennas * noise_ratio * variance.sum()
        sinr = coherent[user] / (scatter + noise_term + coherent[np.arange(len(coherent)) != user].sum())
        rates.append(float((1 - row["pilot_symbols"] / cfg.coherence_symbols) * np.log2(1 + sinr)))
        error += residual.sum()
        selected_power += own.sum()
    return float(error / selected_power), rates


def dense_reference(scenario: Scenario, transform: np.ndarray, optical_noise: float = 0):
    """Construct full channel and observation matrices without eigenmode conditioning."""
    aps, antennas, users = scenario.channel.mean.shape
    width = aps * antennas
    paths = transform.shape[0]
    prior = np.zeros((users * width, users * width))
    sensing = np.zeros((scenario.config.pilots * paths, users * width), dtype=complex)
    for user in range(users):
        antennas_slice = slice(user * width, (user + 1) * width)
        pilot = scenario.assignment[user]
        outputs = slice(pilot * paths, (pilot + 1) * paths)
        prior[antennas_slice, antennas_slice] = scenario.channel.covariance(user)
        sensing[outputs, antennas_slice] = scenario.pilot_energy ** .5 * transform
    receiver = scenario.noise * (transform @ transform.conj().T) + optical_noise * np.eye(paths)
    noise = np.kron(np.eye(scenario.config.pilots), receiver)
    cross = prior @ sensing.conj().T
    weights = np.linalg.solve(sensing @ cross + noise, cross.conj().T).conj().T
    mean = scenario.channel.mean.transpose(2, 0, 1).ravel()
    posterior = (prior - weights @ cross.conj().T).diagonal().real.reshape(users, aps, antennas)
    nmse = posterior.transpose(1, 2, 0).sum(axis=1)[scenario.mask].sum()
    nmse /= antennas * scenario.channel.gain[scenario.mask].sum()
    return weights, sensing @ mean, mean, float(nmse)


def validate(blocks: int = 8192) -> dict:
    """Compare the simulator with independent numerical reference calculations."""
    cfg = BenchmarkConfig(blocks=blocks)
    topology = reference_topology_spec(num_users=8)
    gain = _reference_gains(topology, cfg)
    rows = []
    for row in run_benchmark(topology, cfg)["results"]:
        nmse, rates = _independent_moments(gain, row, cfg)
        rows.append({
            "estimator": row["estimator"], "pilot_scenario": row["pilot_scenario"],
            "aps_per_ue": row["aps_per_ue"], "empirical_nmse": row["nmse"],
            "production_analytical_nmse": row["analytical_nmse"], "reference_nmse": nmse,
            "empirical_se": row["per_ue_se_bps_hz"], "reference_se": rates,
        })

    scenario = ScenarioConfig.from_dict({
        "deployment": {"access_points": 4, "users": 5}, "pilots": 3, "antennas": 2,
        "propagation": {"ap_correlation": .55, "ap_decorrelation_m": 70, "antenna_correlation": .3,
                        "los_probability": .7, "rician_k": 2},
    }).build(42)
    _, observations = next(scenario.trace())
    shape = scenario.channel.mean.shape
    joint = JointLmmse(scenario)
    solver_results = {}
    optical_map, _ = OpticalConfig(rank=3, phase_std_rad=.18).transform(4, np.random.default_rng(42))
    for name, mapping, extra in (("joint", np.eye(4), 0), ("optical", optical_map, .4 * scenario.noise)):
        transfer = np.kron(mapping, np.eye(shape[1]))
        weights, obs_mean, mean, nmse = dense_reference(scenario, transfer, extra)
        projected = np.einsum("rl,lmp->rmp", mapping, observations).astype(complex)
        if extra:
            projected += (extra / 2) ** .5 * (1 + 1j)
        dense = (mean + weights @ (projected.transpose(2, 0, 1).ravel() - obs_mean))
        dense = dense.reshape(shape[2], *shape[:2]).transpose(1, 2, 0)
        if name == "joint":
            available = dict(enumerate(observations))
            actual = np.stack([joint.estimate(ap, available) for ap in available])
        else:
            actual = OpticalEstimator(scenario, mapping, extra).estimate(projected)
        solver_results[name] = {
            "relative_error": float(np.linalg.norm(dense - actual) / np.linalg.norm(dense)),
            "analytical_nmse": nmse,
        }
    return {"blocks": blocks, "seed": cfg.seed, "scalar_rows": rows, "dense_solvers": solver_results}
