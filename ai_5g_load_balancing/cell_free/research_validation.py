"""Reproduce the CSI validation, scaling and optical mesh study."""

import argparse
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from .numerical_validation import validate
from .optical_mesh import mesh_sweep
from .reporting import describe
from .scalability import scalability_sweep


def _scale_summary(rows: list[dict]) -> list[dict]:
    fields = ("ap_correlation", "capacity_bps", "access_points", "rounds")
    key = lambda row: tuple(row[field] for field in fields)
    summary = []
    for coordinates, group in groupby(sorted(rows, key=key), key=key):
        samples = list(group)
        differences = [-row["paired_nmse_vs_local"] for row in samples]
        summary.append({
            **dict(zip(fields, coordinates)), "paired_nmse_gain": describe(differences),
            "local_nmse": describe([row["local_nmse"] for row in samples]),
            "distributed_nmse": describe([row["nmse"] for row in samples]),
            "central_oracle_nmse": describe([row["central_oracle_nmse"] for row in samples]),
            "neighbor_bits_per_ap": float(np.mean([row["neighbor_bits_per_block"] / row["access_points"]
                                                  for row in samples])),
            "modeled_receipt_bits_per_ap": float(np.mean(
                [row["modeled_receipt_bits_per_block"] / row["access_points"] for row in samples]
            )),
            "amortized_added_bits_per_ap": {
                period: {
                    kind: float(np.mean([row["amortized_added_bits_per_ap"][period][kind]
                                         for row in samples]))
                    for kind in ("dense", "parametric")
                } for period in samples[0]["amortized_added_bits_per_ap"]
            },
        })
    return summary


def _figures(data: dict, output: Path):
    from matplotlib.figure import Figure

    output.mkdir(parents=True, exist_ok=True)

    def save(figure, name):
        figure.savefig(output / f"{name}.png", dpi=155, bbox_inches="tight")

    fig = Figure(figsize=(9, 3.8), layout="constrained")
    axes = fig.subplots(1, 2)
    rows = data["validation"]["scalar_rows"]
    for name, marker in (("LS", "o"), ("LMMSE", "^"), ("perfect CSI", "x")):
        group = [row for row in rows if row["estimator"] == name]
        if name != "perfect CSI":
            axes[0].loglog([r["reference_nmse"] for r in group], [r["empirical_nmse"] for r in group],
                           marker=marker, linestyle="none", fillstyle="none", label=name)
        axes[1].plot(np.concatenate([r["reference_se"] for r in group]),
                     np.concatenate([r["empirical_se"] for r in group]),
                     marker=marker, linestyle="none", alpha=.55, fillstyle="none", label=name)
    for axis, title, units in zip(axes, ("Channel error", "Uplink spectral efficiency"),
                                  ("NMSE", "SE (bit/s/Hz)")):
        low, high = axis.get_xlim()
        axis.plot([low, high], [low, high], "--", color=".45", linewidth=1)
        axis.set(title=title, xlabel=f"Independent reference {units}", ylabel=f"Simulated {units}")
        axis.legend(fontsize=8, loc="upper left")
        axis.grid(alpha=.18)
    fig.suptitle(f"Numerical validation with {data['validation']['blocks']:,} coherence blocks")
    save(fig, "numerical-validation")

    summary = data["scaling_summary"]
    largest_round = max(row["rounds"] for row in summary)
    highest_corr = max(row["ap_correlation"] for row in summary)
    rates = sorted({row["capacity_bps"] for row in summary})
    sizes = sorted({row["access_points"] for row in summary})
    fig = Figure(figsize=(7.1, 4), layout="constrained")
    axis = fig.subplots()
    for index, rate in enumerate(rates):
        group = [row for row in summary if row["rounds"] == largest_round and
                 row["ap_correlation"] == highest_corr and row["capacity_bps"] == rate]
        gain = np.array([r["paired_nmse_gain"]["mean"] for r in group])
        intervals = np.array([r["paired_nmse_gain"]["ci95"] or [g, g] for r, g in zip(group, gain)])
        offset = .07 * (index - (len(rates) - 1) / 2)
        coordinates = [sizes.index(r["access_points"]) + offset for r in group]
        capacity = f"{rate / 1e9:g} Gbit/s" if rate >= 1e9 else f"{rate / 1e6:g} Mbit/s"
        axis.errorbar(coordinates, gain, yerr=np.abs(intervals.T - gain), marker="o",
                      color=f"C{index}", capsize=3, label=capacity)
    independent = [row["paired_nmse_gain"]["mean"] for row in summary if row["ap_correlation"] == 0]
    zero_label = "Independent AP controls" if independent and max(map(abs, independent)) < 1e-12 else None
    axis.axhline(0, color=".5", linewidth=1, linestyle="--", label=zero_label)
    axis.set(title=f"Distributed CSI gain after {largest_round} rounds", xlabel="Access points",
             ylabel="Local minus distributed NMSE")
    axis.set_xticks(range(len(sizes)), sizes)
    axis.grid(alpha=.18)
    axis.legend(fontsize=8)
    save(fig, "distributed-scaling")

    size = max(row["access_points"] for row in summary)
    selected = [row for row in summary if row["access_points"] == size and
                row["ap_correlation"] == highest_corr and row["capacity_bps"] == rates[-1]]
    periods = sorted(selected[0]["amortized_added_bits_per_ap"], key=int)
    fig = Figure(figsize=(7.1, 4), layout="constrained")
    axis = fig.subplots()
    for index, period in enumerate(periods):
        for kind, style in (("dense", "-"), ("parametric", "--")):
            axis.plot([r["amortized_added_bits_per_ap"][period][kind] for r in selected],
                      [r["paired_nmse_gain"]["mean"] for r in selected], "o",
                      linestyle=style, color=f"C{index}", label=f"{kind}, refresh {period} blocks")
    axis.set(title=f"Pilot sharing and covariance provisioning at {size} APs",
             xlabel="Added bit/AP per coherence block", ylabel="Local minus distributed NMSE",
             xscale="log")
    axis.grid(alpha=.18)
    axis.legend(fontsize=7, ncol=2)
    save(fig, "covariance-cost")

    mesh = data["optical_mesh"]
    fig = Figure(figsize=(7.1, 4), layout="constrained")
    axis = fig.subplots()
    for index, rank in enumerate(sorted({row["rank"] for row in mesh})):
        for decoder, style in (("Calibrated transfer", "-"), ("Nominal transfer", "--")):
            group = [row for row in mesh if row["rank"] == rank and row["decoder"] == decoder]
            xs = sorted({row["angle_std_rad"] for row in group})
            axis.plot(xs, [np.mean([r["nmse"] for r in group if r["angle_std_rad"] == x]) for x in xs],
                      "o", color=f"C{index}", linestyle=style, label=f"Rank {rank}, {decoder.lower()}")
    axis.set(title="Optical mesh sensitivity to angle error",
             xlabel="Per-rotation angle standard deviation (rad)", ylabel="NMSE")
    axis.grid(alpha=.18)
    axis.legend(fontsize=7)
    save(fig, "optical-mesh")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/research_validation.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/research_validation.json"))
    parser.add_argument("--figures", type=Path, default=Path("artifacts/research_figures"))
    parser.add_argument("--render-only", action="store_true", help="use the saved experiment JSON")
    args = parser.parse_args(argv)
    if args.render_only:
        data = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        spec = json.loads(args.config.read_text(encoding="utf-8"))
        validation = validate(spec["baseline_blocks"])
        print("Independent numerical validation complete", flush=True)
        scaling = scalability_sweep(spec["scalability"])
        print(f"Completed {len(scaling)} paired scaling rows", flush=True)
        data = {"config": spec, "validation": validation, "scalability": scaling,
                "scaling_summary": _scale_summary(scaling), "optical_mesh": mesh_sweep(spec["optical_mesh"])}
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _figures(data, args.figures)
    print(f"Figures written to {args.figures}")


if __name__ == "__main__":
    main()
