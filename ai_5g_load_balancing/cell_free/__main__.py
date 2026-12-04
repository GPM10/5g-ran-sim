"""Run the cell-free uplink benchmark from the repository root."""

import argparse
import json
from pathlib import Path
import sys

from ..topology import load_topology_spec, reference_topology_spec
from .benchmark import BenchmarkConfig, run_benchmark


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "experiment":
        from .experiments import main as experiments

        return experiments(argv[1:])
    defaults = BenchmarkConfig()
    parser = argparse.ArgumentParser(description="Compare cell-free uplink CSI estimators",
                                     epilog="Use 'experiment --help' for research sweeps.")
    parser.add_argument("--topology", type=Path, help="existing simulator topology JSON")
    parser.add_argument("--users", type=int, default=8, help="UE count for the reference topology")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--blocks", type=int, default=defaults.blocks)
    parser.add_argument("--antennas", type=int, default=defaults.antennas_per_ap)
    parser.add_argument("--coherence-symbols", type=int, default=defaults.coherence_symbols)
    parser.add_argument("--reuse-pilots", type=int, help="defaults to half the UE count, rounded down")
    parser.add_argument("--cluster-size", type=int, default=defaults.cluster_size)
    parser.add_argument("--pilot-power-dbm", type=float, default=defaults.pilot_power_dbm)
    parser.add_argument("--data-power-dbm", type=float, default=defaults.data_power_dbm)
    parser.add_argument("--noise-power-dbm", type=float, default=defaults.noise_power_dbm)
    parser.add_argument("--output", type=Path, help="write the full report as JSON")
    args = parser.parse_args(argv)
    try:
        topology = (
            load_topology_spec(args.topology) if args.topology
            else reference_topology_spec(num_users=args.users)
        )
        report = run_benchmark(topology, BenchmarkConfig(
            seed=args.seed,
            blocks=args.blocks,
            antennas_per_ap=args.antennas,
            coherence_symbols=args.coherence_symbols,
            reuse_pilots=args.reuse_pilots,
            cluster_size=args.cluster_size,
            pilot_power_dbm=args.pilot_power_dbm,
            data_power_dbm=args.data_power_dbm,
            noise_power_dbm=args.noise_power_dbm,
        ))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"{len(report['ap_ids'])} APs, {args.antennas} antennas/AP, {report['ue_count']} UEs, "
          f"{args.blocks} coherence blocks (seed {args.seed})")
    print(
        f"{'Pilots':<12} {'APs/UE':>6} {'Estimator':<12} {'NMSE':>11} {'Theory':>11}"
        f" {'Median SE':>11} {'5th pct SE':>11}"
    )
    for row in report["results"]:
        print(
            f"{row['pilot_scenario']:<12} {row['aps_per_ue']:>6} {row['estimator']:<12}"
            f" {row['nmse']:>11.4g} {row['analytical_nmse']:>11.4g}"
            f" {row['median_se_bps_hz']:>11.3f} {row['p05_se_bps_hz']:>11.3f}"
        )
    print("SE in bit/s/Hz, including the uplink pilot overhead")
    if args.output:
        print(f"JSON report written to {args.output}")


if __name__ == "__main__":
    main()
