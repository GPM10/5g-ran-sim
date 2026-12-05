"""Compare radio association policies during a regional WAN slowdown."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from itertools import count
import json
from pathlib import Path

import numpy as np

from .controller import load_aware_policy
from .core import UPF
from .environment import NetworkEnvironment
from .mobility import MobilityConfig
from .models import BaseStation, UserEquipment
from .packet_transport import PacketServer
from .qos import QosConfig, RadioDelivery
from .sdwan_wan import WanLink
from .utils import TelemetryCollector, signal_strength


DT, DURATION, DRAIN = .01, 12, 1
BURST, SLOWDOWN = (3, 10), (4, 7)
WINDOW, TARGET = .25, .95
RADIO_CAPACITY = 1.6 * 5.8984
NORMAL_WAN_MBPS, SLOW_WAN_MBPS = 11, .45
NORMAL_WAN_MS, SLOW_WAN_MS = 6, 18
UPF_MBPS = (9.0, 8.5)
CORE_BUFFER, WAN_BUFFER = .30, .42
DEADLINE_MS = {"urllc": 50, "embb": 180}
POLICIES = {"load_aware": "Load-aware", "path_aware": "Deadline and path-aware"}
MOBILITY = MobilityConfig(time_to_trigger_s=0, interruption_s=.02, require_signal_gain=False)


@dataclass(frozen=True)
class Flow:
    profile: str
    x: float
    normal_mbps: float
    burst_mbps: float
    fixed_cell: int | None = None


FLOWS = (
    (Flow("urllc", 47, .8, 1.0),) * 3 + (Flow("embb", 48, .55, 1.3),) * 2
    + (Flow("embb", 31, .45, 1.6, 0),) * 2 + (Flow("embb", 72, .4, 1.4, 1),) * 2
)


class _ReplayUE(UserEquipment):
    def __init__(self, user_id, flow):
        super().__init__(user_id, flow.x, 60, traffic_profile=flow.profile, mobility_profile="static")
        self.latency_budget_ms = DEADLINE_MS[flow.profile]
        self.flow = flow
        self.slot = 0

    def generate_traffic(self, demand_factor=1):
        now = self.slot * DT
        self.demand = (0.0 if now >= DURATION else
                       self.flow.burst_mbps if BURST[0] <= now < BURST[1] else self.flow.normal_mbps)
        self.backlog_mbits += self.demand * self.slot_duration_s
        self.slot += 1
        return self.demand


class _RegionalPath:
    def __init__(self, region, capacity_mbps, wan=None):
        self.upf = UPF(f"upf-{region}", capacity_mbps / 1000)
        self.core_queue = PacketServer(CORE_BUFFER)
        self.wan = wan
        self.wan_queue = PacketServer(WAN_BUFFER) if wan else None
        self.propagating = []
        self.order = count()

    @property
    def processing_mbps(self):
        return self.upf.capacity_gbps * 1000

    def estimate_s(self, packet_mbits):
        estimate = (self.core_queue.backlog_mbits + packet_mbits) / self.processing_mbps + .002
        if self.wan is not None:
            estimate += (self.wan_queue.backlog_mbits + packet_mbits) / (self.wan.bandwidth_gbps * 1000)
            estimate += self.wan.latency_ms / 1000
        return estimate

    def forward(self, packets: list[RadioDelivery], end_s: float):
        arrivals = sorted(((p.radio_finished_s, p) for p in packets), key=lambda entry: entry[0])
        completed, core_dropped = self.core_queue.feed(arrivals, end_s, self.processing_mbps)
        self.upf.current_throughput_gbps = self.core_queue.sent_mbits / (DT * 1000)
        wan_dropped = []
        propagation = .002
        if self.wan is not None:
            completed, wan_dropped = self.wan_queue.feed(completed, end_s, self.wan.bandwidth_gbps * 1000)
            self.wan.update_utilization(self.wan_queue.sent_mbits / (DT * 1000), self.wan_queue.backlog_mbits)
            propagation += self.wan.latency_ms / 1000
        for time_s, packet in completed:
            heappush(self.propagating, (time_s + propagation, next(self.order), packet))
        delivered = []
        while self.propagating and self.propagating[0][0] <= end_s + 1e-10:
            time_s, _, packet = heappop(self.propagating)
            delivered.append((time_s, packet))
        return delivered, core_dropped, wan_dropped


def _associate(env, paths, policy, ue, cells, packet_size, reconsider):
    if ue.flow.fixed_cell is not None:
        return cells[ue.flow.fixed_cell]
    if ue.serving_bs is not None and not reconsider:
        return cells[ue.serving_bs]
    loads = dict(enumerate(env.prev_loads))
    if policy == "load_aware":
        return load_aware_policy(ue, cells, {"cell_loads": loads})
    signals = [signal_strength(ue, cell) for cell in cells]
    strongest = max(signals)
    budget = ue.latency_budget_ms / 1000
    scores = []
    for cell, signal in zip(cells, signals):
        cell_id = cell.bs_id
        radio_s = (ue.backlog_mbits + packet_size) * (1 + loads[cell_id]) / RADIO_CAPACITY
        hysteresis_s = .008 if ue.serving_bs is not None and ue.serving_bs != cell_id else 0
        score = (radio_s + paths[cell_id].estimate_s(packet_size) + hysteresis_s) / budget
        scores.append(score + .035 * (strongest - signal) if strongest - signal <= 8 else float("inf"))
    return cells[int(np.argmin(scores))]


def _window(time_s):
    return min(int((time_s + 1e-10) / WINDOW), int(DURATION / WINDOW) - 1)


def _run(policy, qos):
    users = [_ReplayUE(i, flow) for i, flow in enumerate(FLOWS)]
    cells = [BaseStation(i, x, 60, height_m=10, carriers=[{
        "name": f"carrier-{i}", "frequency_ghz": frequency, "tx_power_dbm": 20,
        "bandwidth_mhz": 1.6, "resource_blocks": 32, "capacity_mbps": RADIO_CAPACITY,
    }]) for i, (x, frequency) in enumerate(((30, 3.5), (72, 4.0)))]
    wan = WanLink("east-west", "east", "west", latency_ms=NORMAL_WAN_MS,
                  bandwidth_gbps=NORMAL_WAN_MBPS / 1000, jitter_ms=0, packet_loss=0)
    paths = [_RegionalPath("east", UPF_MBPS[0], wan), _RegionalPath("west", UPF_MBPS[1])]
    env = NetworkEnvironment(
        cells, users, telemetry=TelemetryCollector(), qos_config=qos, mobility_config=MOBILITY,
        rl_config={"timestep_s": DT, "scheduler_mode": "deadline", "fading": {"mean_power": True},
                   "demand_shape": {"season_amplitude": 0, "spike_probability": 0}},
    )
    scheduler = env.packet_scheduler
    packets: list[RadioDelivery] = []
    scheduler.on_delivery = packets.append
    windows = int(DURATION / WINDOW)
    offered = {profile: [0] * windows for profile in DEADLINE_MS}
    on_time = {profile: [0] * windows for profile in DEADLINE_MS}
    latencies = {profile: [] for profile in DEADLINE_MS}
    stage_delays = {profile: [] for profile in DEADLINE_MS}
    drop_core, drop_wan, late, timely, user_goodput = (Counter() for _ in range(5))
    trace = []
    previous_offered = [0] * len(users)
    for slot in range(round((DURATION + DRAIN) / DT)):
        now, end = slot * DT, (slot + 1) * DT
        env.step(lambda ue, candidates, _: _associate(
            env, paths, policy, ue, candidates, qos.packet_size_mbits, slot % 10 == 0,
        ))
        for ue in users:
            count_now = scheduler.queues[ue.ue_id].offered
            offered[ue.traffic_profile][_window(now)] += count_now - previous_offered[ue.ue_id]
            previous_offered[ue.ue_id] = count_now
        # The controller observes a capacity change after the first impaired slot.
        slow = SLOWDOWN[0] <= now < SLOWDOWN[1]
        wan.bandwidth_gbps = (SLOW_WAN_MBPS if slow else NORMAL_WAN_MBPS) / 1000
        wan.latency_ms = SLOW_WAN_MS if slow else NORMAL_WAN_MS
        for cell, path in enumerate(paths):
            delivered, core_dropped, wan_dropped = path.forward(
                [packet for packet in packets if packet.cell_id == cell], end,
            )
            drop_core.update(users[p.ue_id].traffic_profile for p in core_dropped)
            drop_wan.update(users[p.ue_id].traffic_profile for p in wan_dropped)
            for arrival, packet in delivered:
                profile = users[packet.ue_id].traffic_profile
                latencies[profile].append((arrival - packet.generated_s) * 1000)
                stage_delays[profile].append(((packet.radio_finished_s - packet.generated_s) * 1000,
                                              (arrival - packet.radio_finished_s) * 1000))
                user_goodput[packet.ue_id] += packet.size_mbits / DURATION
                if arrival <= packet.deadline_s + 1e-10:
                    timely[profile] += 1
                    on_time[profile][_window(packet.generated_s)] += 1
                else:
                    late[profile] += 1
        packets.clear()
        trace.append({
            "time_s": end, "wan_backlog_mbits": paths[0].wan_queue.backlog_mbits,
            "upf_backlog_mbits": [path.core_queue.backlog_mbits for path in paths],
            "wan_capacity_mbps": wan.bandwidth_gbps * 1000,
            "west_flexible_users": sum(u.flow.fixed_cell is None and u.serving_bs == 1 for u in users),
            "west_latency_sensitive_users": sum(u.traffic_profile == "urllc" and u.serving_bs == 1
                                                for u in users),
        })

    fractions = {profile: [success / total if total else None
                           for success, total in zip(on_time[profile], offered[profile])]
                 for profile in DEADLINE_MS}
    after = round(SLOWDOWN[1] / WINDOW)
    during = fractions["urllc"][round(SLOWDOWN[0] / WINDOW):after]
    recovery_required = any(value is not None and value < TARGET for value in during)
    recovery = None
    if recovery_required:
        recovery = next(((i + 2) * WINDOW - SLOWDOWN[1] for i in range(after, windows - 1)
                         if all(value is not None and value >= TARGET
                                for value in fractions["urllc"][i:i + 2])), None)
    classes = {}
    for profile in DEADLINE_MS:
        ids = [u.ue_id for u in users if u.traffic_profile == profile]
        total = sum(offered[profile])
        drops_radio = sum(scheduler.queues[user].missed for user in ids)
        missed = drops_radio + drop_core[profile] + drop_wan[profile] + late[profile]
        delivered = len(latencies[profile])
        medians = np.median(stage_delays[profile], axis=0) if delivered else (None, None)
        classes[profile] = {
            "offered": total, "delivered": delivered, "on_time": timely[profile], "late": late[profile],
            "radio_expired": drops_radio, "upf_dropped": drop_core[profile], "wan_dropped": drop_wan[profile],
            "pending": total - (timely[profile] + missed),
            "deadline_miss_pct_resolved": 100 * missed / (timely[profile] + missed),
            "delivered_p95_ms": float(np.percentile(latencies[profile], 95)) if delivered else None,
            "median_radio_ms": float(medians[0]) if delivered else None,
            "median_after_radio_ms": float(medians[1]) if delivered else None,
            "fifth_percentile_user_goodput_mbps": float(np.percentile([user_goodput[u] for u in ids], 5)),
            "goodput_mbps": sum(user_goodput[u] for u in ids),
        }
    return {"policy": policy, "classes": classes, "recovery_s": recovery,
            "recovery_required": recovery_required,
            "handovers": sum(env.history["handover_count"]), "trace": trace,
            "on_time_fraction_by_origin_window": fractions, "offered_by_origin_window": offered}


def run_benchmark() -> dict:
    qos = QosConfig()
    return {"duration_s": DURATION, "drain_s": DRAIN, "timestep_s": DT,
            "burst_s": BURST, "slowdown_s": SLOWDOWN, "window_s": WINDOW,
            "recovery_on_time_target": TARGET, "packet_mbits": qos.packet_size_mbits,
            "deadlines_ms": DEADLINE_MS, "upf_mbps": {"east": UPF_MBPS[0], "west": UPF_MBPS[1]},
            "wan": {"normal_mbps": NORMAL_WAN_MBPS, "slow_mbps": SLOW_WAN_MBPS,
                    "normal_ms": NORMAL_WAN_MS, "slow_ms": SLOW_WAN_MS, "buffer_mbits": WAN_BUFFER},
            "upf_buffer_mbits": CORE_BUFFER,
            "flows": [asdict(flow) for flow in FLOWS], "mobility": asdict(MOBILITY),
            "results": [_run(policy, qos) for policy in POLICIES]}


def _plot(report: dict, output: Path):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.5, 6.5), layout="constrained")
    axes = figure.subplots(3, 1, sharex=True)
    for color, row in zip(("#345c8b", "#aa5c27"), report["results"]):
        label = POLICIES[row["policy"]]
        fractions = row["on_time_fraction_by_origin_window"]["urllc"]
        windows = np.arange(len(fractions) + 1) * report["window_s"]
        axes[0].stairs(fractions, windows, baseline=None, label=label, color=color)
        times = [point["time_s"] for point in row["trace"]]
        axes[1].plot(times, [point["wan_backlog_mbits"] for point in row["trace"]], color=color)
        axes[2].plot(times, [point["west_flexible_users"] for point in row["trace"]], color=color)
    for axis in axes:
        axis.axvspan(*report["burst_s"], color="#dce4ec", alpha=.55, label="Traffic burst", zorder=0)
        axis.axvspan(*report["slowdown_s"], color="#edceb1", alpha=.6, label="WAN slowdown", zorder=0)
    axes[0].axhline(TARGET, linestyle="--", linewidth=1, color="grey", label="Recovery target")
    axes[0].set(ylabel="On-time fraction", ylim=(-.03, 1.08))
    axes[1].set(ylabel="WAN queue (Mbit)")
    axes[2].set(ylabel="Flexible UEs in west", xlabel="Elapsed time (s)")
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=5, fontsize=8, loc="outside lower center")
    figure.suptitle("Latency-sensitive traffic during a regional WAN slowdown")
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
        recovery = "target maintained" if not row["recovery_required"] else "not reached"
        if row["recovery_s"] is not None:
            recovery = f"{row['recovery_s']:.2f} s"
        print(f"{POLICIES[row['policy']]}: recovery={recovery}, handovers={row['handovers']}")
        for profile, stats in row["classes"].items():
            print(f"  {profile}: p95={stats['delivered_p95_ms']:.2f} ms, "
                  f"misses={stats['deadline_miss_pct_resolved']:.1f}%, "
                  f"goodput={stats['goodput_mbps']:.2f} Mbit/s")


if __name__ == "__main__":
    main()
