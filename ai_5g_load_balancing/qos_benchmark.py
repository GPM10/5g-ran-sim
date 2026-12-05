"""Compare packet schedulers on a paired traffic burst in one radio cell."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .controller import strongest_signal_policy
from .environment import NetworkEnvironment
from .models import BaseStation, UserEquipment
from .qos import QosConfig
from .utils import TelemetryCollector


TIMESTEP_S = .01
DURATION_S = 12
BURST_S = (3, 8)
FLOWS = {
    "urllc": {"users": 3, "normal_mbps": .9, "burst_mbps": 1.15, "deadline_ms": 20},
    "embb": {"users": 6, "normal_mbps": .45, "burst_mbps": 1.8, "deadline_ms": 150},
}
LABELS = {"rr": "Round robin", "pf": "Proportional fair", "deadline": "Deadline-aware"}


class _ReplayUser(UserEquipment):
    def __init__(self, user_id, profile, offered_rates):
        super().__init__(user_id, 62, 60, traffic_profile=profile, mobility_profile="static")
        self.offered_rates = iter(offered_rates)
        self.latency_budget_ms = FLOWS[profile]["deadline_ms"]

    def generate_traffic(self, demand_factor=1.0):
        self.demand = float(next(self.offered_rates)) * demand_factor
        self.backlog_mbits += self.demand * self.slot_duration_s
        return self.demand


def _run_policy(mode: str, config: QosConfig, times: np.ndarray) -> dict:
    users = []
    profiles = {}
    burst = (times >= BURST_S[0]) & (times < BURST_S[1])
    for profile, spec in FLOWS.items():
        offered = np.where(burst, spec["burst_mbps"], spec["normal_mbps"])
        group = [_ReplayUser(len(users) + i, profile, offered) for i in range(spec["users"])]
        users.extend(group)
        profiles[profile] = [user.ue_id for user in group]
    cell = BaseStation(
        0, 60, 60, height_m=10, carriers=[{
            "name": "midband", "frequency_ghz": 3.5, "tx_power_dbm": 20,
            "bandwidth_mhz": 1.1, "resource_blocks": 32,
        }],
    )
    env = NetworkEnvironment(
        [cell], users, telemetry=TelemetryCollector(), qos_config=config,
        rl_config={
            "scheduler_mode": mode, "timestep_s": TIMESTEP_S, "fading": {"mean_power": True},
            "demand_shape": {"season_amplitude": 0, "spike_probability": 0},
        },
    )
    queues = {profile: [env.packet_scheduler.queues[user_id] for user_id in ids]
              for profile, ids in profiles.items()}
    transmitted = dict.fromkeys(profiles, 0.0)
    burst_start, burst_end = (round(time / TIMESTEP_S) for time in BURST_S)
    burst_completions = {profile: 0.0 for profile in profiles}
    series = {profile: {"cumulative_misses": [], "queue_mbits": []} for profile in profiles}
    for slot in range(len(times)):
        if slot == burst_start:
            before_burst = {profile: [len(queue.latencies_ms) for queue in group]
                            for profile, group in queues.items()}
        env.step(strongest_signal_policy)
        if slot + 1 == burst_end:
            burst_completions = {
                profile: min(len(queue.latencies_ms) - initial
                             for queue, initial in zip(group, before_burst[profile]))
                for profile, group in queues.items()
            }
        for profile, ids in profiles.items():
            rate = sum(env.last_user_metrics[user]["throughput"] for user in ids)
            transmitted[profile] += rate * TIMESTEP_S
            series[profile]["cumulative_misses"].append(sum(queue.missed for queue in queues[profile]))
            series[profile]["queue_mbits"].append(sum(queue.backlog_mbits for queue in queues[profile]))

    stats = {}
    for profile, group in queues.items():
        latencies = [delay for queue in group for delay in queue.latencies_ms]
        offered = sum(queue.offered for queue in group)
        missed = sum(queue.missed for queue in group)
        pending = sum(len(queue.packets) for queue in group)
        stats[profile] = {
            "offered_packets": offered, "delivered_packets": len(latencies),
            "missed_packets": missed, "pending_packets": pending,
            "deadline_miss_pct": 100 * missed / (missed + len(latencies)),
            "delivered_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
            "goodput_mbps": len(latencies) * config.packet_size_mbits / DURATION_S,
            "minimum_user_burst_goodput_mbps": (
                burst_completions[profile] * config.packet_size_mbits / (BURST_S[1] - BURST_S[0])
            ),
            "radio_throughput_mbps": transmitted[profile] / DURATION_S,
        }
    return {"scheduler": mode, "classes": stats, "series": series}


def run_benchmark() -> dict:
    config = QosConfig()
    times = np.arange(round(DURATION_S / TIMESTEP_S)) * TIMESTEP_S
    return {
        "duration_s": DURATION_S, "timestep_s": TIMESTEP_S, "burst_s": BURST_S,
        "qos": asdict(config), "flows": FLOWS,
        "results": [_run_policy(mode, config, times) for mode in LABELS],
    }


def _plot(report: dict, output: Path):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.8, 6.6), layout="constrained")
    axes = figure.subplots(2, 2)
    rows = report["results"]
    colors = ("#607695", "#397e75", "#ad621d")
    for column, (profile, title) in enumerate((("urllc", "Latency-sensitive"), ("embb", "Bulk"))):
        chart = axes[0, column]
        traces = axes[1, column]
        times = (np.arange(len(rows[0]["series"][profile]["cumulative_misses"])) + 1) * report["timestep_s"]
        for index, (color, row) in enumerate(zip(colors, rows)):
            stats = row["classes"][profile]
            chart.bar(index, stats["deadline_miss_pct"], color=color, width=.6)
            chart.text(index, stats["deadline_miss_pct"] + .4, f"{stats['deadline_miss_pct']:.1f}%",
                       ha="center", va="bottom", fontsize=9)
            traces.step(times, row["series"][profile]["cumulative_misses"], where="post",
                        color=color, label=LABELS[row["scheduler"]])
        chart.set(title=f"{title} traffic", ylabel="Deadline misses (%)",
                  xticks=range(len(rows)), xticklabels=[LABELS[row["scheduler"]] for row in rows])
        chart.set_ylim(0, max(4, chart.get_ylim()[1] * 1.13))
        traces.axvspan(*report["burst_s"], color="#c6cbd0", alpha=.32, label="Traffic burst")
        traces.set(xlabel="Elapsed time (s)", ylabel="Cumulative deadline misses")
        traces.legend(fontsize=8, loc="upper left")
    figure.suptitle("Radio scheduling under a mixed-traffic burst")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args(argv)
    report = run_benchmark()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        _plot(report, args.plot)
    for row in report["results"]:
        for profile, stats in row["classes"].items():
            print(f"{LABELS[row['scheduler']]:18} {profile:6} "
                  f"p95={stats['delivered_p95_ms']:.2f} ms  misses={stats['deadline_miss_pct']:.1f}%  "
                  f"goodput={stats['goodput_mbps']:.2f} Mbit/s")


if __name__ == "__main__":
    main()
