"""Seed-level statistics for paired CSI experiments."""

from collections import defaultdict
from math import sqrt

import numpy as np


_METRICS = (
    "nmse", "network_nmse", "analytical_nmse", "mean_se_bps_hz", "median_se_bps_hz",
    "p05_se_bps_hz", "energy_efficiency_bits_j", "energy_joules_per_block", "bits_per_update",
    "fronthaul_bps", "neighbor_bits_per_block", "neighbor_bps", "mean_neighbor_age_seconds",
    "mean_control_latency_seconds", "inference_seconds_per_block", "runtime_seconds",
    "experiment_runtime_seconds", "residual", "paired_nmse_vs_local",
)

# Two-sided 95% Student critical values, rounded up. Round degrees of
# freedom down to the next listed value for a conservative interval.
_CRITICAL = {1: 12.707, 2: 4.303, 3: 3.183, 4: 2.777, 5: 2.571, 6: 2.447,
             7: 2.365, 8: 2.307, 9: 2.263, 10: 2.229, 15: 2.132, 20: 2.086,
             30: 2.043, 60: 2.001, 120: 1.980}


def describe(values: list[float]) -> dict:
    """Report mean, sample deviation and conservative 95% t interval across seeds."""
    count = len(values)
    mean = float(np.mean(values))
    deviation, interval = None, None
    if count > 1:
        deviation = float(np.std(values, ddof=1))
        critical = _CRITICAL[max(df for df in _CRITICAL if df < count)]
        width = critical * deviation / sqrt(count)
        interval = [mean - width, mean + width]
    return {"mean": mean, "std": deviation, "ci95": interval, "seed_count": count}


def aggregate(rows: list[dict]) -> list[dict]:
    """Group seeds by experiment settings and calculate within-seed differences."""
    keys = ("sweep", "value", "candidate", "pilot_scenario", "aps_per_ue")
    methods = ("policy", "estimator", "architecture")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        group = tuple((key, row[key]) for key in keys if key in row)
        method = next(((name, row[name]) for name in methods if name in row), ("method", "default"))
        grouped[group][method].append(row)
    results = []
    for group, algorithms in grouped.items():
        comparison_order = ("LMMSE", "Ideal raw pilots", "Local LMMSE", "Fresh local",
                            "Approximate local LMMSE", "central_pilots", "Fixed")
        reference = next((method for name in comparison_order for method in algorithms
                          if method[1] == name), next(iter(algorithms)))
        for method, entries in algorithms.items():
            item = {**dict(group), method[0]: method[1],
                    "reference": reference[1], "seed_count": len({entry["seed"] for entry in entries}),
                    "sample_count": sum(entry.get("samples", entry.get("benchmark", {}).get("blocks", 0))
                                        for entry in entries), "metrics": {}, "paired_difference": {}}
            for metric in _METRICS:
                seeded = {row["seed"]: row[metric] for row in entries if row.get(metric) is not None}
                if not seeded:
                    continue
                item["metrics"][metric] = describe(list(seeded.values()))
                if method != reference:
                    other = {row["seed"]: row[metric] for row in algorithms[reference]
                             if row.get(metric) is not None}
                    paired = [value - other[seed] for seed, value in seeded.items() if seed in other]
                    if paired:
                        item["paired_difference"][metric] = describe(paired)
            results.append(item)
    return results
