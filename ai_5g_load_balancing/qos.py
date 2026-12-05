"""Packet deadlines and resource-block scheduling for the RAN simulator."""

from collections import deque
from dataclasses import dataclass, field
from math import ceil, isfinite
from typing import Callable

import numpy as np


_TOLERANCE = 1e-10


@dataclass(frozen=True)
class QosConfig:
    packet_size_mbits: float = .012
    deadline_share: float = .75

    def __post_init__(self):
        if not isfinite(self.packet_size_mbits) or self.packet_size_mbits <= _TOLERANCE:
            raise ValueError("packet size must be finite and positive")
        if not 0 <= self.deadline_share <= 1:
            raise ValueError("deadline share must be between zero and one")


@dataclass
class _Packet:
    arrival_s: float
    remaining_mbits: float


@dataclass(frozen=True)
class RadioDelivery:
    ue_id: int
    cell_id: int
    generated_s: float
    radio_finished_s: float
    deadline_s: float
    size_mbits: float


@dataclass
class PacketQueue:
    """FIFO packets from one UE flow with a common relative deadline."""

    packet_size_mbits: float
    deadline_s: float
    packets: deque[_Packet] = field(default_factory=deque, init=False)
    remainder_mbits: float = field(default=0, init=False)
    backlog_mbits: float = field(default=0, init=False)
    offered: int = field(default=0, init=False)
    missed: int = field(default=0, init=False)
    latencies_ms: list[float] = field(default_factory=list, init=False)

    def __post_init__(self):
        if not isfinite(self.packet_size_mbits) or self.packet_size_mbits <= _TOLERANCE:
            raise ValueError("packet size must be finite and positive")
        if not isfinite(self.deadline_s) or self.deadline_s <= 0:
            raise ValueError("packet deadline must be finite and positive")

    @property
    def next_deadline(self) -> float:
        return self.packets[0].arrival_s + self.deadline_s

    def enqueue(self, mbits: float, now: float) -> None:
        """Create full packets once the offered traffic contains enough bits."""
        total = self.remainder_mbits + mbits
        count = int((total + _TOLERANCE) // self.packet_size_mbits)
        admitted = count * self.packet_size_mbits
        self.remainder_mbits = max(0.0, total - admitted)
        self.backlog_mbits += admitted
        self.offered += count
        self.packets.extend(_Packet(now, self.packet_size_mbits) for _ in range(count))

    def serve(self, rate_mbps: float, start: float, end: float,
              on_delivery: Callable[[float, float], None] | None = None) -> tuple[float, float]:
        """Return transmitted Mbits and the mean delay of packets completed in the slot."""
        cursor = start
        transmitted = 0.0
        completed = len(self.latencies_ms)
        while self.packets:
            packet = self.packets[0]
            deadline = self.next_deadline
            available = max(0.0, min(deadline, end) - cursor)
            sent = min(packet.remaining_mbits, rate_mbps * available)
            if sent:
                cursor += sent / rate_mbps
                transmitted += sent
                packet.remaining_mbits -= sent
                self.backlog_mbits -= sent
            if packet.remaining_mbits <= _TOLERANCE:
                self.backlog_mbits -= packet.remaining_mbits
                self.packets.popleft()
                self.latencies_ms.append((cursor - packet.arrival_s) * 1000)
                if on_delivery is not None:
                    on_delivery(packet.arrival_s, cursor)
            elif deadline <= end + _TOLERANCE:
                self.backlog_mbits -= packet.remaining_mbits
                self.packets.popleft()
                self.missed += 1
            else:
                break
        self.backlog_mbits = max(0.0, self.backlog_mbits) if self.packets else 0.0
        latencies = self.latencies_ms[completed:]
        if latencies:
            latency = sum(latencies) / len(latencies)
        else:
            latency = (end - self.packets[0].arrival_s) * 1000 if self.packets else 0.0
        return transmitted, latency


def _allocate(weights: np.ndarray, blocks: int, rotation: int) -> np.ndarray:
    shares = blocks * weights / weights.sum()
    allocation = np.floor(shares).astype(int)
    remaining = blocks - int(allocation.sum())
    order = np.roll(np.arange(len(weights)), -(rotation % len(weights)))
    ranked = order[np.argsort(-(shares - allocation)[order], kind="stable")]
    allocation[ranked[:remaining]] += 1
    return allocation


class PacketScheduler:
    """Maintain flow state and allocate radio resources under an explicit policy."""

    def __init__(self, users, config: QosConfig, timestep_s: float, mode: str):
        if mode not in {"rr", "pf", "deadline"}:
            raise ValueError("packet scheduling requires rr, pf, or deadline mode")
        if not isfinite(timestep_s) or timestep_s <= 0:
            raise ValueError("packet scheduling requires a positive timestep")
        self.config = config
        self.timestep_s = timestep_s
        self.mode = mode
        self.on_delivery: Callable[[RadioDelivery], None] | None = None
        self.reset(users)

    def reset(self, users) -> None:
        self.slot = 0
        self.queues = {
            ue.ue_id: PacketQueue(self.config.packet_size_mbits, ue.latency_budget_ms / 1000)
            for ue in users
        }
        for ue in users:
            self.queues[ue.ue_id].enqueue(ue.backlog_mbits, 0)
            ue.backlog_mbits = self.queues[ue.ue_id].backlog_mbits

    def enqueue(self, ue) -> None:
        queue = self.queues[ue.ue_id]
        queue.enqueue(ue.demand * self.timestep_s, self.slot * self.timestep_s)
        ue.backlog_mbits = queue.backlog_mbits

    def serve(self, ue, rate_mbps: float) -> tuple[float, float]:
        queue = self.queues[ue.ue_id]
        handler = self.on_delivery

        def deliver(generated, completed):
            handler(RadioDelivery(ue.ue_id, ue.serving_bs, generated, completed,
                                  generated + queue.deadline_s, queue.packet_size_mbits))

        sent, latency = queue.serve(rate_mbps, self.slot * self.timestep_s,
                                    (self.slot + 1) * self.timestep_s,
                                    deliver if handler is not None else None)
        ue.backlog_mbits = queue.backlog_mbits
        return sent / self.timestep_s, latency

    def allocate(self, users, rates_per_rb, blocks: int, remaining_mbits: np.ndarray) -> dict[int, int]:
        """Reserve a fair share and use the deadline share on the earliest expiries."""
        weights = np.array([1 / max(ue.avg_throughput_mbps, .1) for ue in users]
                           if self.mode == "pf" else [1.0] * len(users))
        reserved = int(self.config.deadline_share * blocks) if self.mode == "deadline" else 0
        ids = [ue.ue_id for ue in users]
        bits_per_rb = np.array(rates_per_rb) * self.timestep_s
        allocation = _allocate(weights, blocks - reserved, self.slot)
        if reserved:
            order = sorted(range(len(users)), key=lambda index: (
                self.queues[ids[index]].next_deadline, (index - self.slot) % len(users),
            ))
            for index in order:
                demand = max(0, remaining_mbits[index] - allocation[index] * bits_per_rb[index])
                if bits_per_rb[index] <= 0:
                    continue
                count = min(reserved, ceil(demand / bits_per_rb[index]))
                allocation[index] += count
                reserved -= count
                if not reserved:
                    break
            if reserved:
                allocation += _allocate(weights, reserved, self.slot)
        remaining_mbits[:] = np.maximum(0, remaining_mbits - allocation * bits_per_rb)
        return dict(zip(ids, map(int, allocation)))
