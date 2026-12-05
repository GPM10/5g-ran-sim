"""Adjacent-mode interference model for the DCT projection."""

import numpy as np

from .optical_processing import OpticalConfig, OpticalEstimator
from .scenarios import CsiMetrics, ScenarioConfig


def decompose_orthogonal(matrix: np.ndarray) -> tuple[np.ndarray, list[tuple[int, float]]]:
    """Reduce a real orthogonal transform to signs using adjacent Givens rotations."""
    matrix = np.real_if_close(np.asarray(matrix))
    if np.iscomplexobj(matrix) or matrix.ndim != 2 or not matrix.size or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("the mesh reference requires a nonempty, real square matrix")
    matrix = matrix.astype(float, copy=True)
    rotations = []
    for column in range(len(matrix) - 1):
        for lower in range(len(matrix) - 1, column, -1):
            upper = lower - 1
            angle = np.arctan2(matrix[lower, column], matrix[upper, column])
            cosine, sine = np.cos(angle), np.sin(angle)
            matrix[upper:lower + 1] = (np.array([[cosine, sine], [-sine, cosine]])
                                       @ matrix[upper:lower + 1])
            rotations.append((upper, float(angle)))
    diagonal = np.diag(np.sign(matrix.diagonal()))
    if not np.allclose(matrix, diagonal, atol=1e-10):
        raise ValueError("the mesh reference requires a real orthogonal matrix")
    return diagonal, rotations


def synthesize_mesh(diagonal: np.ndarray, rotations: list[tuple[int, float]], errors: np.ndarray) -> np.ndarray:
    """Replay the inverse rotations with optional independent angle offsets."""
    transfer = diagonal.copy()
    for (upper, angle), error in reversed(list(zip(rotations, errors, strict=True))):
        cosine, sine = np.cos(angle + error), np.sin(angle + error)
        pair = np.array([[cosine, -sine], [sine, cosine]])
        transfer[upper:upper + 2] = pair @ transfer[upper:upper + 2]
    return transfer


def mesh_sweep(spec: dict) -> list[dict]:
    """Measure ideal- and calibrated-decoder sensitivity to mesh angle offsets."""
    config = ScenarioConfig.from_dict(spec["scenario"])
    size = config.deployment.access_points
    attenuation = 10 ** (-spec["insertion_loss_db"] / 20)
    if not 0 < attenuation <= 1:
        raise ValueError("mesh insertion loss must be nonnegative and finite")
    nominal, _ = OpticalConfig().transform(size, np.random.default_rng(0))
    signs, rotations = decompose_orthogonal(nominal)
    rows = []
    for seed in spec["seeds"]:
        case = config.build(seed)
        samples = list(case.trace())
        rng = np.random.default_rng(np.random.SeedSequence([seed, 19]))
        angle_standard = rng.standard_normal(len(rotations))
        optical_noise = spec["noise_to_wireless_ratio"] * case.noise
        noise_shape = (len(samples), size, config.antennas, config.pilots)
        receiver_noise = np.sqrt(optical_noise / 2) * (
            rng.standard_normal(noise_shape) + 1j * rng.standard_normal(noise_shape)
        )
        for error in spec["angle_std_rad"]:
            transfer = attenuation * synthesize_mesh(signs, rotations, angle_standard * error)
            for rank in spec["ranks"]:
                physical, ideal = transfer[:rank], attenuation * nominal[:rank]
                matched = OpticalEstimator(case, physical, optical_noise)
                mismatched = OpticalEstimator(case, ideal, optical_noise)
                metrics = [CsiMetrics(case), CsiMetrics(case)]
                for (channel, pilots), noise in zip(samples, receiver_noise):
                    projected = np.einsum("rl,lmp->rmp", physical, pilots) + noise[:rank]
                    for estimator, metric in zip((matched, mismatched), metrics):
                        metric.add(estimator.estimate(projected), channel)
                for label, metric in zip(("Calibrated transfer", "Nominal transfer"), metrics):
                    rows.append({
                        "seed": seed, "rank": rank, "angle_std_rad": error, "decoder": label,
                        "nmse": metric.report()["nmse"], "two_mode_rotations": len(rotations),
                        "transfer_relative_error": float(np.linalg.norm(physical - ideal) / np.linalg.norm(ideal)),
                        "operator_norm": float(np.linalg.norm(physical, ord=2)),
                    })
    return rows
