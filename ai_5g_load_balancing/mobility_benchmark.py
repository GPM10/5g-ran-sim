"""Replay pedestrian and vehicular routes through the RAN handover model."""

import argparse
from dataclasses import asdict, replace
import json
from math import ceil, isfinite
from pathlib import Path

import numpy as np

from .controller import strongest_signal_policy
from .environment import NetworkEnvironment
from .handover_interfaces import HandoverInterfaceConfig
from .mobility import MobilityConfig
from .models import BaseStation, UserEquipment
from .utils import TelemetryCollector, signal_strength


ROUTES = {
    "boundary": [(20, 20), (59, 20), (61, 20), (59, 20), (61, 20), (100, 20)],
    "coverage_gap": [(30, 20), (60, 120), (90, 20)],
}
SPEEDS_M_S = {"pedestrian": 1.5, "vehicular": 12.0}
CELL_EDGE_MARGIN_DB = 3.0
CELLS = ((0, 30, 20), (1, 90, 20))


def _waypoints(route: list[tuple[int, int]], speed: float, timestep: float) -> list[dict]:
    coordinates = np.asarray(route, dtype=float)
    segments = np.linalg.norm(np.diff(coordinates, axis=0), axis=1)
    lengths = np.r_[0, np.cumsum(segments)]
    slots = ceil(lengths[-1] / (speed * timestep)) + 1
    distances = np.arange(slots) * speed * timestep
    xs = np.interp(distances, lengths, coordinates[:, 0])
    ys = np.interp(distances, lengths, coordinates[:, 1])
    return [{"x": float(x), "y": float(y), "speed_m_s": speed} for x, y in zip(xs, ys)]


def _run_route(route, waypoints, profile, config, timestep, interfaces=None):
    carrier = [{"name": "midband", "frequency_ghz": 3.5, "bandwidth_mhz": 20, "tx_power_dbm": 20}]
    cells = [BaseStation(cell_id, x, y, height_m=10, carriers=carrier) for cell_id, x, y in CELLS]
    ue = UserEquipment(0, waypoints[0]["x"], waypoints[0]["y"],
                       traffic_profile="control", trajectory=waypoints)
    environment = NetworkEnvironment(
        cells, [ue], telemetry=TelemetryCollector(), mobility_config=config,
        handover_interface_config=interfaces,
        rl_config={
            "timestep_s": timestep,
            "demand_shape": {"season_amplitude": 0, "spike_probability": 0},
            "fading": {"mean_power": True},
        },
    )
    trace = []
    for slot in range(len(waypoints)):
        environment.step(strongest_signal_policy)
        metrics = environment.last_user_metrics[0]
        power_gap = abs(signal_strength(ue, cells[0]) - signal_strength(ue, cells[1]))
        trace.append({
            "time_s": slot * timestep, "x_m": float(ue.x), "y_m": float(ue.y),
            "serving_cell": metrics["serving_cell"],
            "throughput_mbps": float(metrics["throughput"]),
            "unavailable_reason": metrics["unavailable_reason"],
            "handover": metrics["handover"], "ping_pong": metrics["ping_pong"],
            "radio_link_failure": metrics["radio_link_failure"], "recovered": metrics["recovered"],
            "cell_edge": bool(power_gap <= CELL_EDGE_MARGIN_DB),
        })
    edge_rates = [row["throughput_mbps"] for row in trace if row["cell_edge"]]
    result = {
        "route": route, "profile": profile,
        "observed_seconds": len(trace) * timestep,
        "without_radio_service_s": sum(row["unavailable_reason"] is not None for row in trace) * timestep,
        "handover_interruption_s": sum(row["unavailable_reason"] == "handover_interruption"
                                      for row in trace) * timestep,
        "mean_throughput_mbps": float(np.mean([row["throughput_mbps"] for row in trace])),
        "cell_edge_p05_mbps": float(np.percentile(edge_rates, 5)) if edge_rates else None,
        "cell_edge_samples": len(edge_rates),
        "final_serving_cell": trace[-1]["serving_cell"],
        "handovers": sum(row["handover"] for row in trace),
        "ping_pongs": sum(row["ping_pong"] for row in trace),
        "radio_link_failures": sum(row["radio_link_failure"] for row in trace),
        "recoveries": sum(row["recovered"] for row in trace),
        "trace": trace,
    }
    if environment.handover_interfaces is not None:
        events = environment.handover_interfaces.events
        starts = {event["transaction"]: event["time_s"]
                  for event in events if event["event"] == "preparation_started"}
        preparation_times = [event["time_s"] - starts[event["transaction"]]
                             for event in events if event["event"] == "prepared"]
        switch_times = [event["time_s"] - starts[event["transaction"]]
                        for event in events if event["event"] == "radio_switched"]
        result["signaling"] = {
            "preparation_starts": len(starts),
            "preparation_timeouts": sum(event["event"] == "timed_out" and event["phase"] == "preparation"
                                        for event in events),
            "target_rejections": sum(event["event"] == "rejected" for event in events),
            "path_switch_acknowledgements": sum(event["event"] == "path_switch_acknowledged" for event in events),
            "handover_notifications": sum(event["event"] == "handover_notified" for event in events),
            "mean_preparation_s": float(np.mean(preparation_times)) if preparation_times else None,
            "mean_preparation_to_radio_switch_s": float(np.mean(switch_times)) if switch_times else None,
        }
        result["signaling_events"] = events
    return result


def run_benchmark(timestep_s: float = 0.1, *, compare_interfaces: bool = False) -> dict:
    """Compare immediate and guarded handovers with the same routes and timers."""
    if not isfinite(timestep_s) or timestep_s < .01:
        raise ValueError("the benchmark timestep must be finite and at least 0.01 s")
    guarded = MobilityConfig(failure_dbm=-47, recovery_dbm=-45)
    if compare_interfaces:
        policies = {"radio_only": guarded, "xn": guarded, "n2": guarded, "slow_xn": guarded}
        interfaces = {
            "xn": HandoverInterfaceConfig(mode="xn"),
            "n2": HandoverInterfaceConfig(mode="n2"),
            "slow_xn": HandoverInterfaceConfig(mode="xn", xn_delay_ms=200),
        }
    else:
        policies = {"immediate": replace(guarded, hysteresis_db=0, time_to_trigger_s=0),
                    "guarded": guarded}
        interfaces = {}
    results = []
    for route, coordinates in ROUTES.items():
        for profile, speed in SPEEDS_M_S.items():
            path = _waypoints(coordinates, speed, timestep_s)
            for name, config in policies.items():
                results.append({"policy": name, **_run_route(
                    route, path, profile, config, timestep_s, interfaces.get(name),
                )})
    report = {
        "timestep_s": timestep_s, "routes": ROUTES, "speed_m_s": SPEEDS_M_S, "cells": CELLS,
        "cell_edge_margin_db": CELL_EDGE_MARGIN_DB,
        "policies": {name: asdict(config) for name, config in policies.items()}, "results": results,
    }
    if compare_interfaces:
        report["handover_interfaces"] = {name: asdict(config) for name, config in interfaces.items()}
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestep-s", type=float, default=.1)
    parser.add_argument("--compare-interfaces", action="store_true",
                        help="compare radio-only, Xn, N2, and delayed Xn handovers")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(args.timestep_s, compare_interfaces=args.compare_interfaces)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for row in report["results"]:
        edge = row["cell_edge_p05_mbps"]
        edge_text = f"{edge:.2f} Mbit/s" if edge is not None else "unavailable"
        details = (f"{row['route']:12} {row['profile']:10} {row['policy']:10} "
                   f"handovers={row['handovers']} ping-pongs={row['ping_pongs']} "
                   f"radio failures={row['radio_link_failures']} recoveries={row['recoveries']} "
                   f"outage={row['without_radio_service_s']:.2f} s edge p05={edge_text}")
        if "signaling" in row:
            stats = row["signaling"]
            duration = stats["mean_preparation_s"]
            prep = f"{1000 * duration:.1f} ms" if duration is not None else "unavailable"
            details += (f" prep={prep} timeouts={stats['preparation_timeouts']} "
                        f"final_cell={row['final_serving_cell']}")
        print(details)


if __name__ == "__main__":
    main()
