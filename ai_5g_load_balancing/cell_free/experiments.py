"""Reproduce cell-free CSI experiments and export their data and metadata."""

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import shutil
import subprocess
from time import perf_counter

import numpy as np

from ..topology import reference_topology_spec
from .async_network import asynchronous_sweep
from .benchmark import BenchmarkConfig, _run_pilot_case, _watts
from .phy import large_scale_gain, strongest_ap_mask
from .optical_processing import optical_sweep
from .learning import learning_sweep
from .energy_model import energy_sweep
from .orchestration import orchestration_sweep
from .reporting import aggregate
from .scenarios import wireless_sweep
from .transport_experiment import transport_sweep
from .distributed_csi import distributed_sweep


def baseline_sweep(spec: dict) -> list[dict]:
    """Run one-factor-at-a-time sweeps with paired channel draws."""
    config = BenchmarkConfig(**spec.get("benchmark", {}))
    network = {"users": 8, "access_points": 5, **spec.get("network", {})}
    seeds = spec.get("seeds", [config.seed])
    axes = spec.get("sweeps", {"pilot_power_dbm": [0, 10, 20, 30]})
    rows = []
    for axis, values in axes.items():
        if not values:
            raise ValueError(f"{axis} requires at least one sweep value")
        for value in values:
            case = dict(network)
            settings = config
            snr_db = None
            if axis in network or axis == "pilot_symbols":
                case[axis] = value
            elif axis == "received_pilot_snr_db":
                snr_db = value
            else:
                settings = replace(config, **{axis: value})
            users, aps = case["users"], case["access_points"]
            if not isinstance(users, int) or users < 1:
                raise ValueError("the UE count must be a positive integer")
            topology = reference_topology_spec(num_users=users)
            if not isinstance(aps, int) or not 1 <= aps <= len(topology.base_stations):
                raise ValueError("the legacy topology supports one to five APs")
            topology.base_stations = topology.base_stations[:aps]
            parameters = [settings.frequency_ghz, settings.path_loss_exponent]
            if not np.all(np.isfinite(parameters)) or min(parameters) <= 0:
                raise ValueError("frequency and path-loss exponent must be finite and positive")
            gain = large_scale_gain(topology, settings.frequency_ghz, settings.path_loss_exponent)
            if not np.all(np.isfinite(gain) & (gain > 0)):
                raise ValueError("topology must produce finite positive gains")
            if settings.blocks < 2 or settings.antennas_per_ap < 1:
                raise ValueError("at least two blocks and one antenna per AP are required")
            if settings.cluster_size < 1:
                raise ValueError("cluster size must be positive")
            sizes = dict.fromkeys((1, min(settings.cluster_size, aps), aps))
            masks = {size: strongest_ap_mask(gain, size) for size in sizes}
            counts = [case["pilot_symbols"]] if "pilot_symbols" in case else [users]
            if "pilot_symbols" not in case and users > 1:
                reuse = users // 2 if settings.reuse_pilots is None else settings.reuse_pilots
                if not 1 <= reuse < users:
                    raise ValueError("reused pilot count must be between one and the UE count")
                counts.append(reuse)
            if not seeds:
                raise ValueError("at least one seed is required")
            for seed in ([value] if axis == "seed" else seeds):
                channel_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
                for pilots in counts:
                    if not isinstance(pilots, int) or not 1 <= pilots < settings.coherence_symbols:
                        raise ValueError("pilot symbols must be positive and below the coherence length")
                    scenario = "orthogonal" if pilots >= users else "reuse"
                    # Reference SNR is the median across all links after unit-norm pilot projection.
                    reference = 10 * np.log10(np.median(gain))
                    noise_dbm = settings.noise_power_dbm
                    offset = 10 * np.log10(pilots) + reference - noise_dbm
                    power_dbm = settings.pilot_power_dbm if snr_db is None else snr_db - offset
                    run = replace(settings, seed=seed, pilot_power_dbm=float(power_dbm))
                    results = _run_pilot_case(
                        scenario, pilots, gain, masks, run, channel_seed, noise_seed, diagnostics=True,
                    )
                    rows.extend({
                        "sweep": axis, "value": value, "seed": seed,
                        "users": users, "access_points": aps, "benchmark": asdict(run),
                        "pilot_power_dbm": run.pilot_power_dbm,
                        "median_received_pilot_snr_db": float(power_dbm + offset),
                        **result,
                    } for result in results)
    return rows


def save_report(output: Path, experiment: str, spec: dict, rows: list[dict], runtime: float) -> None:
    """Export complete run data and a flat CSV suitable for analysis."""
    try:
        location = Path(__file__).resolve().parent
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=location, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        working_tree_dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=location, text=True, stderr=subprocess.DEVNULL,
        ).strip())
    except (OSError, subprocess.SubprocessError):
        commit = None
        working_tree_dirty = None
    output.mkdir(parents=True, exist_ok=True)
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for package in ("matplotlib", "torch"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    payload = {
        "experiment": experiment, "algorithm_version": "1.0", "git_commit": commit,
        "git_working_tree_dirty": working_tree_dirty,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": versions, "runtime_seconds": runtime, "config": spec,
        "results": rows, "aggregate": aggregate(rows),
    }
    (output / "metrics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({
            key: json.dumps(value) if isinstance(value, (list, dict)) else value
            for key, value in row.items()
        } for row in rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    runners = {"baseline": baseline_sweep, "wireless": wireless_sweep, "fronthaul": transport_sweep,
               "distributed": distributed_sweep, "asynchronous": asynchronous_sweep,
               "optical": optical_sweep, "learning": learning_sweep, "energy": energy_sweep,
               "orchestration": orchestration_sweep}
    parser.add_argument("experiment", choices=[*runners, "suite"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/csi_experiment"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.experiment == "suite":
            if args.config is None:
                raise ValueError("suite requires a configuration file")
            spec = json.loads(args.config.read_text(encoding="utf-8"))
            for name, file in spec["experiments"].items():
                if name not in runners:
                    raise ValueError(f"unknown suite experiment {name!r}")
                command = [name, "--config", str(args.config.parent / file),
                           "--output", str(args.output / name)]
                main(command + (["--no-plots"] if args.no_plots else []))
            if not args.no_plots and spec.get("figures"):
                destination = args.output / "figures"
                destination.mkdir(exist_ok=True)
                for name, relative in spec["figures"].items():
                    if Path(name).name != name or Path(relative).is_absolute() or ".." in Path(relative).parts:
                        raise ValueError("figure paths must stay inside the experiment output")
                    for extension in ("png", "svg"):
                        shutil.copyfile(args.output / f"{relative}.{extension}", destination / f"{name}.{extension}")
            return
        spec = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
        started = perf_counter()
        rows = runners[args.experiment](spec)
        if not rows:
            raise ValueError("experiment must produce at least one result")
        save_report(args.output, args.experiment, spec, rows, perf_counter() - started)
        if not args.no_plots:
            from .visualization import (
                plot_async, plot_baseline, plot_distributed, plot_energy, plot_learning, plot_optical,
                plot_orchestration, plot_transport,
                plot_wireless,
            )

            plots = {"baseline": plot_baseline, "wireless": plot_wireless, "fronthaul": plot_transport,
                     "distributed": plot_distributed, "asynchronous": plot_async, "optical": plot_optical,
                     "learning": plot_learning, "energy": plot_energy, "orchestration": plot_orchestration}
            plots[args.experiment](rows, args.output)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"Exported {len(rows)} results to {args.output}")


if __name__ == "__main__":
    main()
