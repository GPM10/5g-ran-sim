"""Temporal parameters for stationary first-order channel dynamics."""

from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True)
class TemporalConfig:
    velocity_mps: float = 6
    coherence_seconds: float | None = None
    doppler_hz: float | None = None
    rho: float | None = None

    def parameters(self, frequency_ghz: float, update_seconds: float) -> tuple[float, float, float | None]:
        """Return lag-one correlation, Doppler and the exponential time constant."""
        if not isfinite(self.velocity_mps) or self.velocity_mps < 0:
            raise ValueError("velocity must be finite and nonnegative")
        doppler = (self.velocity_mps * frequency_ghz * 1e9 / 299_792_458
                   if self.doppler_hz is None else self.doppler_hz)
        if not isfinite(doppler) or doppler < 0:
            raise ValueError("Doppler frequency must be finite and nonnegative")
        coherence = self.coherence_seconds
        if coherence is None and doppler:
            coherence = .423 / doppler
        if coherence is not None and (not isfinite(coherence) or coherence <= 0):
            raise ValueError("coherence time must be finite and positive")
        rho = self.rho if self.rho is not None else (1 if coherence is None else exp(-update_seconds / coherence))
        if not isfinite(rho) or abs(rho) > 1:
            raise ValueError("temporal correlation must be in [-1, 1]")
        return rho, doppler, coherence
