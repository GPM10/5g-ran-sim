"""Association policies independent of channel estimation."""

import numpy as np

from .phy import strongest_ap_mask


def cluster_mask(gain: np.ndarray, method: str, count: int, threshold_db: float = 6) -> np.ndarray:
    """Return one or more serving APs per UE from long-term power gains."""
    if method == "single":
        return strongest_ap_mask(gain, 1)
    if method == "all":
        return np.ones_like(gain, dtype=bool)
    if method == "strongest":
        if not 1 <= count <= gain.shape[0]:
            raise ValueError("cluster size must be between one and the AP count")
        return strongest_ap_mask(gain, count)
    if method == "threshold":
        if not np.isfinite(threshold_db) or threshold_db < 0:
            raise ValueError("association threshold must be a finite nonnegative dB margin")
        return gain >= gain.max(axis=0) * 10 ** (-threshold_db / 10)
    raise ValueError(f"unknown clustering method {method!r}")
