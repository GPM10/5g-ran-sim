"""Figures generated from exported experiment rows."""

from pathlib import Path

from matplotlib.figure import Figure
import numpy as np


def save_figure(figure: Figure, output: Path, name: str) -> None:
    """Save both raster and vector versions of a research figure."""
    for extension in ("png", "svg"):
        figure.savefig(output / f"{name}.{extension}", dpi=160, bbox_inches="tight")


def plot_baseline(rows: list[dict], output: Path) -> None:
    """Visualise accuracy, clustering, SE distribution and MC convergence."""
    power_rows = [
        row for row in rows if row["sweep"] in {"pilot_power_dbm", "received_pilot_snr_db"}
    ]
    representative = power_rows or rows
    first_sweep = representative[0]["sweep"]
    representative = [row for row in representative if row["sweep"] == first_sweep]
    all_aps = [row for row in representative if row["aps_per_ue"] == row["access_points"]]
    x_label = {
        "pilot_power_dbm": "Pilot transmit power (dBm)",
        "received_pilot_snr_db": "Median post-correlation pilot SNR across links (dB)",
    }.get(first_sweep, first_sweep.replace("_", " ").capitalize())
    for name in ("analytical_nmse", "estimator_nmse", "pilot_reuse"):
        figure = Figure(figsize=(6, 4), layout="constrained")
        axes = figure.subplots()
        for scenario in ("orthogonal", "reuse"):
            for estimator in ("LS", "LMMSE"):
                if name == "pilot_reuse" and estimator != "LMMSE":
                    continue
                chosen = [
                    row for row in all_aps
                    if row["pilot_scenario"] == scenario and row["estimator"] == estimator
                ]
                xs = sorted({row["value"] for row in chosen})
                if not xs:
                    continue
                label = f"{estimator}, {scenario}"
                for metric in (("nmse", "analytical_nmse") if name == "analytical_nmse" else ("nmse",)):
                    ys = [np.mean([row[metric] for row in chosen if row["value"] == x]) for x in xs]
                    axes.semilogy(xs, ys, "o-" if metric == "nmse" else "--", label=f"{label} ({metric})")
        axes.set(xlabel=x_label, ylabel="NMSE")
        axes.legend(fontsize=7)
        save_figure(figure, output, name)

    reference = [
        row for row in representative
        if row["value"] == representative[-1]["value"] and row["estimator"] == "LMMSE"
    ]
    for name in ("cluster_se", "se_cdf", "nmse_convergence"):
        figure = Figure(figsize=(6, 4), layout="constrained")
        axes = figure.subplots()
        for scenario in sorted({row["pilot_scenario"] for row in reference}):
            selected = [row for row in reference if row["pilot_scenario"] == scenario]
            sizes = sorted({row["aps_per_ue"] for row in selected})
            full = [row for row in selected if row["aps_per_ue"] == sizes[-1]]
            if name == "cluster_se":
                for metric, label in (("median_se_bps_hz", "median"), ("p05_se_bps_hz", "5th percentile")):
                    axes.plot(sizes, [np.mean([r[metric] for r in selected if r["aps_per_ue"] == s])
                                     for s in sizes], "o-", label=f"{scenario}, {label}")
                axes.set(xlabel="APs per UE", ylabel="Spectral efficiency (bit/s/Hz)")
            elif name == "se_cdf":
                values = np.sort(np.concatenate([row["per_ue_se_bps_hz"] for row in full]))
                axes.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=scenario)
                axes.set(xlabel="Per-UE spectral efficiency (bit/s/Hz)", ylabel="Empirical CDF")
            else:
                row = full[0]
                trace = row["nmse_convergence"]
                axes.semilogx([sample["blocks"] for sample in trace],
                              [sample["nmse"] / row["analytical_nmse"] for sample in trace],
                              label=f"{scenario}, seed {row['seed']}")
                axes.axhline(1, color="grey", linestyle="--")
                axes.set(xlabel="Monte Carlo blocks", ylabel="Empirical NMSE / analytical NMSE")
        axes.legend(fontsize=8)
        save_figure(figure, output, name)


def plot_wireless(rows: list[dict], output: Path) -> None:
    """Plot serving links and performance across deployment parameters."""
    geometry = rows[0]["geometry"]
    aps, users, mask = map(np.asarray, (geometry["ap_xy"], geometry["ue_xy"], geometry["mask"]))
    figure = Figure(figsize=(6, 5), layout="constrained")
    axes = figure.subplots()
    for ap, user in zip(*np.where(mask)):
        axes.plot([aps[ap, 0], users[user, 0]], [aps[ap, 1], users[user, 1]], color="0.75", linewidth=.65)
    axes.scatter(*aps.T, marker="^", label="AP")
    axes.scatter(*users.T, label="UE")
    axes.set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
    axes.legend()
    save_figure(figure, output, "network_topology")
    for axis in dict.fromkeys(row["sweep"] for row in rows):
        figure = Figure(figsize=(9, 4), layout="constrained")
        nmse, se = figure.subplots(1, 2)
        subset = [row for row in rows if row["sweep"] == axis]
        xs = list(dict.fromkeys(row["value"] for row in subset))
        for estimator in ("LS", "LMMSE"):
            group = [row for row in subset if row["estimator"] == estimator]
            for panel, metric, suffix in ((nmse, "nmse", ""), (se, "median_se_bps_hz", " median"),
                                          (se, "p05_se_bps_hz", " 5th percentile")):
                panel.plot(xs, [np.mean([row[metric] for row in group if row["value"] == x])
                                for x in xs], "o-", label=estimator + suffix)
        nmse.set(xlabel=axis, ylabel="NMSE", yscale="log")
        se.set(xlabel=axis, ylabel="Spectral efficiency (bit/s/Hz)")
        nmse.legend()
        se.legend(fontsize=8)
        save_figure(figure, output, f"wireless_{axis.replace('.', '_')}")


def plot_sweep(rows: list[dict], output: Path, prefix: str, series: str,
               metrics: tuple[tuple[str, str], ...]) -> None:
    """Plot experiment sample means by sweep value and algorithm."""
    labels = {
        "bits": "Bits per real component",
        "pilot_power_dbm": "Pilot transmit power (dBm)",
        "capacity_bps": "Capacity per link (bit/s)",
        "length_km": "Fibre length (km)",
        "velocity_mps": "User velocity (m/s)",
        "noise_to_wireless_ratio": "Optical / wireless noise variance",
        "phase_std_rad": "Input phase error std (rad)",
        "rank": "Optical output rank",
        "rounds": "Communication rounds",
        "access_points": "Number of APs",
    }
    markers = ("o", "s", "^", "x", "D", "P", "v")
    styles = ("-", "--", "-.", ":")
    for axis in dict.fromkeys(row["sweep"] for row in rows):
        subset = [row for row in rows if row["sweep"] == axis]
        figure = Figure(figsize=(4.5 * len(metrics), 4), layout="constrained")
        panels = figure.subplots(1, len(metrics), squeeze=False)[0]
        for index, name in enumerate(dict.fromkeys(row[series] for row in subset)):
            group = [row for row in subset if row[series] == name]
            xs = list(dict.fromkeys(row["value"] for row in group))
            for panel, (metric, label) in zip(panels, metrics):
                points = []
                for x in xs:
                    values = [row[metric] for row in group if row["value"] == x and row[metric] is not None]
                    if values:
                        points.append((x, np.mean(values)))
                if points:
                    panel.plot(*zip(*points), color=f"C{index % 10}", markersize=4,
                               marker=markers[index % len(markers)],
                               linestyle=styles[index % len(styles)], label=name)
                panel.set(xlabel=labels.get(axis, axis.replace("_", " ").capitalize()), ylabel=label)
        for panel in panels:
            if panel.lines:
                panel.legend(fontsize=8)
        save_figure(figure, output, f"{prefix}_{axis.replace('.', '_')}")


def plot_transport(rows: list[dict], output: Path) -> None:
    plot_sweep(rows, output, "fronthaul", "architecture",
               (("nmse", "NMSE"), ("mean_se_bps_hz", "Spectral efficiency (bit/s/Hz)"),
                ("bits_per_update", "Bits per block")))
    figure = Figure(figsize=(6, 4), layout="constrained")
    axes = figure.subplots()
    for architecture in dict.fromkeys(row["architecture"] for row in rows):
        group = [row for row in rows if row["architecture"] == architecture]
        axes.scatter([row["bits_per_update"] for row in group], [row["nmse"] for row in group],
                     s=12, alpha=.65, label=architecture)
    axes.set(xlabel="Transmitted bits per block", ylabel="NMSE", yscale="log")
    axes.legend(fontsize=8)
    save_figure(figure, output, "fronthaul_accuracy_overhead")
    figure = Figure(figsize=(6, 4), layout="constrained")
    axes = figure.subplots()
    for architecture in dict.fromkeys(row["architecture"] for row in rows):
        group = [row for row in rows if row["architecture"] == architecture and row["sweep"] == "bits"
                 and row["mean_control_message_bits"] is not None
                 and row["mean_control_latency_seconds"] is not None]
        if group:
            axes.scatter([row["mean_control_message_bits"] for row in group],
                         [1e6 * row["mean_control_latency_seconds"] for row in group],
                         s=16, alpha=.65, label=architecture)
    if axes.collections:
        axes.legend(fontsize=8)
    axes.set(xlabel="Mean control message size (bits)", ylabel="Mean control latency (µs)")
    save_figure(figure, output, "fronthaul_control_latency")


def plot_distributed(rows: list[dict], output: Path) -> None:
    plot_sweep(rows, output, "distributed", "estimator",
               (("nmse", "NMSE"), ("neighbor_bits_per_block", "Cumulative neighbor bits/block"),
                ("residual", "Normalised update energy")))
    figure = Figure(figsize=(6, 4), layout="constrained")
    axes = figure.subplots()
    for estimator in dict.fromkeys(row["estimator"] for row in rows):
        group = [row for row in rows if row["estimator"] == estimator]
        axes.scatter([row["neighbor_bits_per_block"] for row in group], [row["nmse"] for row in group],
                     s=20, alpha=.7, label=estimator)
    axes.set(xlabel="Cumulative neighbor bits per block", ylabel="NMSE")
    axes.legend(fontsize=8)
    save_figure(figure, output, "distributed_accuracy_bits")


def plot_async(rows: list[dict], output: Path) -> None:
    plot_sweep(rows, output, "async", "estimator",
               (("nmse", "NMSE"), ("mean_se_bps_hz", "Spectral efficiency (bit/s/Hz)"),
                ("neighbor_bits_per_block", "Neighbor bits per block")))
    figure = Figure(figsize=(6, 4), layout="constrained")
    axes = figure.subplots()
    selected = [row for row in rows if row["age_bins"] and row["sweep"] == rows[0]["sweep"]
                and row["value"] == rows[0]["value"]]
    samples = [item for row in selected for item in row["age_bins"]]
    ages = sorted({item["age_seconds"] for item in samples})
    for metric, label in (("local_nmse", "Asynchronous local"), ("predicted_nmse", "Age-aware prediction")):
        points = []
        for age in ages:
            group = [item for item in samples if item["age_seconds"] == age]
            points.append(np.average([item[metric] for item in group],
                                     weights=[item["samples"] for item in group]))
        if points:
            axes.plot(np.asarray(ages) * 1000, points, "o-", label=label)
    if axes.lines:
        axes.legend()
    axes.set(xlabel="Age of the AP's own pilot observation (ms)", ylabel="Mean AP NMSE")
    save_figure(figure, output, "async_nmse_vs_age")
    figure = Figure(figsize=(6, 4), layout="constrained")
    axes = figure.subplots()
    case = [row for row in rows if row["sweep"] == rows[0]["sweep"] and row["value"] == rows[0]["value"]]
    for estimator in ("Ideal synchronous neighbors", "Asynchronous local", "Stale joint", "Age-aware prediction"):
        traces = [row["nmse_over_time"] for row in case if row["estimator"] == estimator]
        if traces:
            mean_trace = np.mean(traces, axis=0)
            blocks = np.arange(1, len(mean_trace) + 1)
            axes.plot(blocks, mean_trace.cumsum() / blocks, label=estimator)
    if axes.lines:
        axes.legend(fontsize=8)
    axes.set(xlabel="Elapsed coherence blocks", ylabel="Cumulative mean NMSE")
    save_figure(figure, output, "async_error_over_time")


def plot_optical(rows: list[dict], output: Path) -> None:
    plot_sweep(rows, output, "optical", "estimator",
               (("nmse", "NMSE"), ("mean_se_bps_hz", "Spectral efficiency (bit/s/Hz)"),
                ("pilot_output_bits_per_block", "Digital pilot bits per block")))


def plot_learning(rows: list[dict], output: Path) -> None:
    plot_sweep(rows, output, "learning", "estimator",
               (("nmse", "Test NMSE"), ("neighbor_bits_per_block", "Neighbor bits per block"),
                ("inference_seconds_per_block", "Inference seconds per block")))
    figure = Figure(figsize=(6, 4), layout="constrained")
    axes = figure.subplots()
    histories = {(row["seed"], row["estimator"]): row["history"] for row in rows if row["history"]}
    for estimator in sorted({name for _, name in histories}):
        samples = [history for (_, name), history in histories.items() if name == estimator]
        for metric, style in (("training_loss", "-"), ("validation_loss", "--")):
            axes.plot([row["epoch"] for row in samples[0]],
                      np.mean([[row[metric] for row in history] for history in samples], axis=0),
                      style, label=f"{estimator}, {metric.replace('_', ' ')}")
    axes.set(xlabel="Epoch", ylabel="Scaled complex-component MSE")
    axes.legend(fontsize=8)
    save_figure(figure, output, "learning_loss")


def plot_energy(rows: list[dict], output: Path) -> None:
    figure = Figure(figsize=(12, 4), layout="constrained")
    panels = figure.subplots(1, 3)
    for panel, axis in zip(panels, ("pilot_power_dbm", "cluster_size", "bits")):
        values = sorted({row[axis] for row in rows})
        samples = [[row["energy_efficiency_bits_j"] / 1e6 for row in rows if row[axis] == value]
                   for value in values]
        panel.boxplot(samples)
        panel.set(xticks=np.arange(1, len(values) + 1), xticklabels=values,
                  xlabel=axis.replace("_", " "), ylabel="Achievable Mbit/J")
    save_figure(figure, output, "energy_efficiency")
    for field, flag, xlabel in (
        ("energy_joules_per_block", "pareto_accuracy_energy", "Energy per block (J)"),
        ("bits_per_update", "pareto_accuracy_communication", "Bits per block"),
    ):
        figure = Figure(figsize=(6, 4), layout="constrained")
        axes = figure.subplots()
        groups = [[row for row in rows if row["candidate"] == candidate]
                  for candidate in sorted({row["candidate"] for row in rows})]
        x = [np.mean([row[field] for row in group]) for group in groups]
        y = [np.mean([row["network_nmse"] for row in group]) for group in groups]
        on_front = np.array([group[0][flag] for group in groups])
        axes.scatter(np.asarray(x)[~on_front], np.asarray(y)[~on_front], label="Other candidates")
        axes.scatter(np.asarray(x)[on_front], np.asarray(y)[on_front], label="Pareto front")
        axes.set(xlabel=xlabel, ylabel="Network NMSE")
        axes.legend()
        save_figure(figure, output, flag)


def plot_orchestration(rows: list[dict], output: Path) -> None:
    plot_sweep(rows, output, "orchestration", "policy",
               (("network_nmse", "Network NMSE"), ("mean_se_bps_hz", "Spectral efficiency (bit/s/Hz)"),
                ("bits_per_update", "Bits per block")))
