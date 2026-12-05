"""Export an offline interactive replay from an interface benchmark JSON."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path

from .mobility_benchmark import CELLS


_CASES = ("xn", "n2", "slow_xn")
_ASSETS = Path(__file__).with_name("replay_assets")


def _service_segments(trace: list[dict]) -> list[list]:
    segments = []
    previous = None
    for slot, sample in enumerate(trace):
        state = (sample["serving_cell"], round(sample["throughput_mbps"], 4),
                 sample["unavailable_reason"])
        if state != previous:
            segments.append([slot, *state])
            previous = state
    return segments


def replay_data(report: dict) -> dict:
    """Keep the shared route once and encode each run's service state changes."""
    dt = report["timestep_s"]
    if not isfinite(dt) or dt <= 0:
        raise ValueError("the benchmark timestep must be positive and finite")
    configs = report.get("handover_interfaces", {})
    groups = {}
    for row in report["results"]:
        policy = row["policy"]
        if policy not in _CASES:
            continue
        route, profile = row["route"], row["profile"]
        group = groups.setdefault((route, profile), {
            "route": route, "profile": profile, "speed": report["speed_m_s"][profile],
            "positions": [], "cases": {},
        })
        trace = row["trace"]
        if not trace or any(not isclose(sample["time_s"], slot * dt, rel_tol=0, abs_tol=1e-8)
                            for slot, sample in enumerate(trace)):
            raise ValueError("replay requires a nonempty, regularly sampled trace")
        positions = [[round(sample["x_m"], 3), round(sample["y_m"], 3)] for sample in trace]
        if group["positions"] and positions != group["positions"]:
            raise ValueError(f"{route}/{profile} policies must replay the same positions")
        if policy in group["cases"]:
            raise ValueError(f"duplicate {policy} trace for {route}/{profile}")
        group["positions"] = positions
        stats = row["signaling"]
        group["cases"][policy] = {
            "segments": _service_segments(trace),
            "events": sorted(row["signaling_events"], key=lambda event: event["time_s"]),
            "stats": {
                "preparation": stats["mean_preparation_s"], "outage": row["without_radio_service_s"],
                "handovers": row["handovers"], "timeouts": stats["preparation_timeouts"],
                "finalCell": row["final_serving_cell"],
            },
        }
    if not groups or any(set(group["cases"]) != set(_CASES) for group in groups.values()):
        raise ValueError("use a complete mobility benchmark generated with --compare-interfaces")
    return {
        "dt": dt, "cells": report.get("cells", CELLS), "routes": report.get("routes", {}),
        "scenarios": list(groups.values()),
        "delays": {policy: configs[policy] for policy in _CASES},
    }


def export_replay(source: Path, destination: Path) -> None:
    """Write a single HTML file that can be opened locally without a server."""
    report = json.loads(source.read_text(encoding="utf-8"))
    payload = json.dumps(replay_data(report), separators=(",", ":"), allow_nan=False)
    template = (_ASSETS / "replay.html").read_text(encoding="utf-8")
    # Escape '<' so benchmark text cannot terminate the JSON script element.
    page = (template.replace("/* REPLAY_CSS */", (_ASSETS / "replay.css").read_text(encoding="utf-8"))
            .replace("/* REPLAY_JS */", (_ASSETS / "replay.js").read_text(encoding="utf-8"))
            .replace("__REPLAY_DATA__", payload.replace("<", "\\u003c")))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(page, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ran_handover_replay.html"))
    args = parser.parse_args(argv)
    try:
        export_replay(args.source, args.output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"Replay written to {args.output}")


if __name__ == "__main__":
    main()
