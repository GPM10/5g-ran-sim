"""Digital optical-fibre links, queues and complex scalar quantisation."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Quantization:
    bits: int = 8
    component_range: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.bits, int) or not 1 <= self.bits <= 16:
            raise ValueError("quantisation resolution must be an integer from 1 to 16")
        if self.component_range is not None and (
            not isfinite(self.component_range) or self.component_range <= 0
        ):
            raise ValueError("fixed component range must be finite and positive")

    def encode(self, samples: np.ndarray) -> "Quantized":
        """Quantise real and imaginary parts with a shared symmetric midrise range."""
        values = np.stack((samples.real, samples.imag))
        if not np.all(np.isfinite(values)):
            raise ValueError("quantisation requires finite samples")
        adaptive = self.component_range is None
        scale = np.max(abs(values), initial=0) if adaptive else self.component_range
        if scale == 0:
            # An adaptive zero scale signals an all-zero payload.
            codes = np.zeros(values.shape, dtype=np.uint16)
        else:
            levels = 1 << self.bits
            normal = np.clip(values / scale, -1, 1)
            codes = np.floor((normal + 1) * (levels / 2)).clip(0, levels - 1).astype(np.uint16)
        return Quantized(codes, self.bits, float(scale), 64 if adaptive else 0,
                         int(np.count_nonzero(abs(values) > scale)))


@dataclass(frozen=True)
class Quantized:
    codes: np.ndarray
    resolution: int
    scale: float
    metadata_bits: int
    saturated: int

    @property
    def bit_count(self) -> int:
        return self.codes.size * self.resolution + self.metadata_bits

    def decode(self) -> np.ndarray:
        levels = 1 << self.resolution
        parts = ((self.codes.astype(float) + .5) * (2 / levels) - 1) * self.scale
        return parts[0] + 1j * parts[1]


@dataclass(frozen=True)
class LinkConfig:
    capacity_bps: float = 1e9
    length_km: float = 2
    processing_seconds: float = 0
    max_queue_seconds: float | None = None
    loss_probability: float = 0
    available: bool = True
    jitter_seconds: float = 0
    protocol_bits: int = 128

    def __post_init__(self) -> None:
        for value in (self.length_km, self.processing_seconds, self.jitter_seconds):
            if not isfinite(value) or value < 0:
                raise ValueError("length and delays must be finite and nonnegative")
        if not isfinite(self.capacity_bps) or self.capacity_bps <= 0:
            raise ValueError("capacity must be finite and positive")
        if not 0 <= self.loss_probability <= 1:
            raise ValueError("loss probability must be in [0, 1]")
        if not isinstance(self.protocol_bits, int) or self.protocol_bits < 0:
            raise ValueError("protocol bits must be a nonnegative integer")
        if self.max_queue_seconds is not None and (
            not isfinite(self.max_queue_seconds) or self.max_queue_seconds < 0
        ):
            raise ValueError("maximum queue delay must be finite and nonnegative")

    @property
    def propagation_seconds(self) -> float:
        return self.length_km * 1000 / 2e8


@dataclass(frozen=True)
class Message:
    source: int
    destination: int
    generated: float
    arrival: float | None
    bits: int
    serialization_seconds: float
    queue_seconds: float
    processing_seconds: float
    propagation_seconds: float
    jitter_seconds: float
    status: str
    payload: object = None
    version: int = 0
    expires: float | None = None

    def usable_at(self, now: float) -> bool:
        return (self.status == "delivered" and self.arrival is not None and self.arrival <= now
                and (self.expires is None or now <= self.expires))


class Link:
    """FIFO serialization with loss after transmission and optional queue admission."""

    def __init__(self, source: int, destination: int, config: LinkConfig, rng: np.random.Generator):
        self.source = source
        self.destination = destination
        self.config = config
        self.rng = rng
        self.next_free = 0.0
        self.last_ready = 0.0
        self.transmitted_bits = 0
        self.intervals: list[tuple[float, float]] = []

    def send(self, payload_bits: int, generated: float, *, payload: object = None,
             version: int = 0, expires: float | None = None, available: bool = True,
             computation_seconds: float = 0) -> Message:
        cfg = self.config
        if (not isinstance(payload_bits, int) or payload_bits < 0 or not isfinite(generated)
                or generated < 0 or not isfinite(computation_seconds) or computation_seconds < 0):
            raise ValueError("invalid message size, generation time or computation delay")
        processing = cfg.processing_seconds + computation_seconds
        ready = generated + processing
        if ready < self.last_ready:
            raise ValueError("enqueue messages in computation-ready order")
        self.last_ready = ready
        bits = payload_bits + cfg.protocol_bits
        queue = max(self.next_free - ready, 0)
        serialization = bits / cfg.capacity_bps
        arrival, jitter = None, 0.0
        if not cfg.available or not available:
            status = "unavailable"
        elif cfg.max_queue_seconds is not None and queue > cfg.max_queue_seconds:
            status = "queue_rejected"
        else:
            start = ready + queue
            self.next_free = start + serialization
            self.intervals.append((start, self.next_free))
            self.transmitted_bits += bits
            if self.rng.random() < cfg.loss_probability:
                status = "lost"
            else:
                jitter = float(self.rng.uniform(0, cfg.jitter_seconds))
                arrival = self.next_free + cfg.propagation_seconds + jitter
                status = "delivered"
        return Message(self.source, self.destination, generated, arrival, bits, serialization,
                       queue, processing, cfg.propagation_seconds, jitter, status, payload,
                       version, expires)

    def utilization(self, blocks: int, block_seconds: float) -> tuple[float, float]:
        """Return mean and peak serialization duty cycle on the observed blocks."""
        busy = np.zeros(blocks)
        for start, end in self.intervals:
            for block in range(int(start // block_seconds), min(blocks, int(end // block_seconds) + 1)):
                busy[block] += max(0, min(end, (block + 1) * block_seconds)
                                   - max(start, block * block_seconds))
        duty = (busy / block_seconds).clip(0, 1)
        return float(duty.mean()), float(duty.max())
