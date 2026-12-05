"""Causal FIFO serialization at a configurable service rate."""

from collections import deque
from dataclasses import dataclass
from math import isfinite

from .qos import RadioDelivery


@dataclass
class _QueuedPacket:
    packet: RadioDelivery
    remaining_mbits: float


class PacketServer:
    """Finite drop-tail queue with a resumable transmission at its head."""

    def __init__(self, buffer_mbits: float):
        if not isfinite(buffer_mbits) or buffer_mbits <= 0:
            raise ValueError("the packet buffer must have positive finite capacity")
        self.buffer_mbits = buffer_mbits
        self.queue: deque[_QueuedPacket] = deque()
        self.backlog_mbits = 0.0
        self.now_s = 0.0
        self.sent_mbits = 0.0

    def _advance(self, until_s: float, rate_mbps: float) -> list[tuple[float, RadioDelivery]]:
        completed = []
        cursor = self.now_s
        while self.queue and rate_mbps > 0:
            head = self.queue[0]
            available_mbits = max(until_s - cursor, 0) * rate_mbps
            if available_mbits + 1e-10 < head.remaining_mbits:
                head.remaining_mbits -= available_mbits
                self.sent_mbits += available_mbits
                self.backlog_mbits -= available_mbits
                break
            cursor = min(until_s, cursor + head.remaining_mbits / rate_mbps)
            self.sent_mbits += head.remaining_mbits
            self.backlog_mbits -= head.remaining_mbits
            completed.append((cursor, self.queue.popleft().packet))
        self.backlog_mbits = max(0.0, self.backlog_mbits) if self.queue else 0.0
        self.now_s = until_s
        return completed

    def feed(self, arrivals: list[tuple[float, RadioDelivery]], end_s: float, rate_mbps: float
             ) -> tuple[list[tuple[float, RadioDelivery]], list[RadioDelivery]]:
        """Interleave ordered arrivals with service and classify buffer drops."""
        if not isfinite(rate_mbps) or rate_mbps < 0 or not isfinite(end_s) or end_s < self.now_s:
            raise ValueError("invalid service rate or interval")
        previous = self.now_s
        for at_s, _ in arrivals:
            if not isfinite(at_s) or at_s < previous - 1e-10 or at_s > end_s + 1e-10:
                raise ValueError("packet arrivals must be ordered within the service interval")
            previous = at_s
        completed, dropped = [], []
        self.sent_mbits = 0.0
        for at_s, packet in arrivals:
            completed.extend(self._advance(min(end_s, max(at_s, self.now_s)), rate_mbps))
            if self.backlog_mbits + packet.size_mbits > self.buffer_mbits + 1e-10:
                dropped.append(packet)
            else:
                self.queue.append(_QueuedPacket(packet, packet.size_mbits))
                self.backlog_mbits += packet.size_mbits
        completed.extend(self._advance(end_s, rate_mbps))
        return completed, dropped
