"""Cost the neighborhood estimator's traffic and model provisioning."""

from dataclasses import replace
from math import sqrt

import numpy as np

from .distributed_csi import CooperationGraph, run_cooperation
from .fronthaul import LinkConfig, Quantization
from .scenarios import Scenario, ScenarioConfig


def covariance_provisioning(graph: CooperationGraph, rounds: int, users: int, *,
                            word_bits: int = 32, header_bits: int = 128) -> dict:
    """Count complete provisioning refreshes, with one message per destination."""
    neighborhoods = [{ap} for ap in range(len(graph.neighbors))]
    result = []
    for _ in range(rounds):
        neighborhoods = [
            neighbors.union(*(neighborhoods[source] for source in graph.neighbors[ap]))
            for ap, neighbors in enumerate(neighborhoods)
        ]
        dense = parametric = 0
        sizes = [len(neighbors) for neighbors in neighborhoods]
        for size in sizes:
            if size > 1:
                # Local gains and diagonal correlations are already known.
                shared_gains = users * (size - 1)
                dense += header_bits + word_bits * (shared_gains + size * (size - 1) // 2)
                # Two coordinates per remote AP and two shared kernel parameters.
                parametric += header_bits + word_bits * (shared_gains + 2 * (size - 1) + 2)
        result.append({"dense_bits": dense, "parametric_bits": parametric,
                       "mean_neighborhood_aps": float(np.mean(sizes))})
    return result


def central_expected_nmse(scenario: Scenario) -> float:
    """Compute the raw-pilot oracle from the Gaussian posterior diagonal."""
    model = scenario.channel
    antennas = scenario.config.antennas
    aps, users = model.gain.shape
    residuals = np.zeros_like(model.gain)
    modes = np.linalg.eigvalsh(model.array_correlation)
    for pilot in range(scenario.config.pilots):
        group = np.flatnonzero(scenario.assignment == pilot)
        if not len(group):
            continue
        sigma = [model.ap_correlation * np.sqrt(np.outer(model.scatter[:, u], model.scatter[:, u]))
                 for u in group]
        aggregate = np.sum(sigma, axis=0)
        # Solve once per pilot and eigenmode for the stacked UE cross-covariances.
        joint = np.concatenate(sigma, axis=1)
        for mode in modes:
            system = scenario.pilot_energy * mode * aggregate + scenario.noise * np.eye(aps)
            cross = (scenario.pilot_energy ** .5 * mode) * joint
            solved = np.linalg.solve(system, cross)
            recovered = np.sum(cross * solved, axis=0).reshape(len(group), aps).T
            residuals[:, group] += mode * model.scatter[:, group] - recovered
    return float(residuals[scenario.mask].sum() / (antennas * model.gain[scenario.mask].sum()))


def scalability_sweep(spec: dict) -> list[dict]:
    """Evaluate scaling, round costs and amortized provisioning on paired traces."""
    scenario = ScenarioConfig.from_dict(spec["scenario"])
    rates = spec["capacity_bps"]
    link_defaults = spec.get("link", {})
    rounds, degree = spec["rounds"], spec["degree"]
    quantizer = Quantization(**spec["quantization"])
    periods = spec["refresh_blocks"]
    word_bits = spec.get("provision_word_bits", 32)
    link_header = link_defaults.get("protocol_bits", LinkConfig().protocol_bits)
    if not periods or any(period < 1 for period in periods):
        raise ValueError("provisioning needs positive refresh periods")
    rows = []
    for aps in spec["access_points"]:
        area = round(scenario.deployment.area_m * sqrt(aps / scenario.deployment.access_points))
        for correlation in spec["ap_correlation"]:
            cfg = replace(scenario, deployment=replace(scenario.deployment, access_points=aps, area_m=area),
                          propagation=replace(scenario.propagation, ap_correlation=correlation))
            for seed in spec["seeds"]:
                case = cfg.build(seed)
                oracle = central_expected_nmse(case)
                graph = CooperationGraph.build(np.asarray(case.geometry()["ap_xy"]), degree)
                provisions = covariance_provisioning(graph, rounds, cfg.deployment.users,
                                                     word_bits=word_bits, header_bits=link_header)
                for rate in rates:
                    link = LinkConfig(**(link_defaults | {"capacity_bps": rate}))
                    results = run_cooperation(case, rounds, degree, link, quantizer, seed,
                                              include_central=False)
                    baseline = next(row for row in results if row["estimator"] == "Local LMMSE")
                    delivered = 0.0
                    for row in results:
                        if row["estimator"] != "Distributed LMMSE":
                            continue
                        step = row["rounds"]
                        provision = provisions[step - 1]
                        pilot_bits = row["neighbor_bits_per_block"]
                        delivered += row["delivered_neighbor_messages_per_block"]
                        receipt_bits = delivered * (link_header + 32)
                        exchange_bits = pilot_bits + receipt_bits
                        rows.append({
                            "access_points": aps, "area_m": area, "seed": seed,
                            "ap_correlation": correlation, "capacity_bps": rate, "rounds": step,
                            "local_nmse": baseline["nmse"], "central_oracle_nmse": oracle,
                            "modeled_receipt_bits_per_block": receipt_bits,
                            **provision, **row,
                            "amortized_added_bits_per_ap": {
                                str(period): {
                                    "dense": (exchange_bits + provision["dense_bits"] / period) / aps,
                                    "parametric": (exchange_bits + provision["parametric_bits"] / period) / aps,
                                } for period in periods
                            },
                        })
    return rows
