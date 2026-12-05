"""Slot-based handover, radio-link failure, and reattachment."""

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

from .handover_interfaces import HandoverInterfaces


@dataclass(frozen=True)
class MobilityConfig:
    hysteresis_db: float = 3.0
    time_to_trigger_s: float = 0.3
    interruption_s: float = 0.2
    failure_dbm: float = -100.0
    failure_timer_s: float = 0.3
    recovery_dbm: float = -97.0
    recovery_delay_s: float = 0.3
    ping_pong_window_s: float = 2.0
    require_signal_gain: bool = True

    def __post_init__(self):
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("mobility thresholds and timers must be finite")
        if min(self.hysteresis_db, self.time_to_trigger_s, self.interruption_s,
               self.failure_timer_s, self.recovery_delay_s, self.ping_pong_window_s) < 0:
            raise ValueError("mobility hysteresis and timers must be nonnegative")
        if self.recovery_dbm < self.failure_dbm:
            raise ValueError("recovery threshold must be at least the failure threshold")


@dataclass(frozen=True)
class MobilityDecision:
    serving_cell: int | None
    unavailable_reason: str | None = None
    handover: bool = False
    ping_pong: bool = False
    radio_link_failure: bool = False
    recovered: bool = False


@dataclass
class _UserMobility:
    candidate: int | None = None
    candidate_since: int = 0
    weak_since: int | None = None
    recovery_since: int | None = None
    last_handover: tuple[int, int, int] | None = None


class MobilityTracker:
    """Evaluate cell requests once per slot against received-power measurements."""

    def __init__(self, config: MobilityConfig, timestep_s: float,
                 interfaces: HandoverInterfaces | None = None):
        if not isfinite(timestep_s) or timestep_s <= 0:
            raise ValueError("mobility timestep must be finite and positive")
        self.config = config
        self.timestep_s = timestep_s
        self.users: dict[int, _UserMobility] = {}
        self.interfaces = interfaces

    def decide(self, user_id: int, serving: int | None, requested: int,
               power_dbm: Mapping[int, float], slot: int) -> MobilityDecision:
        cfg = self.config
        state = self.users.setdefault(user_id, _UserMobility())
        now = slot * self.timestep_s

        def reached(start: int, duration: float) -> bool:
            return (slot - start) * self.timestep_s + 1e-12 >= duration

        if serving is None:
            recovering = state.recovery_since is not None
            strongest = max(power_dbm, key=power_dbm.__getitem__)
            ready = not recovering or reached(state.recovery_since, cfg.recovery_delay_s)
            if not ready or power_dbm[strongest] < cfg.recovery_dbm:
                reason = "radio_link_failure" if recovering else "no_coverage"
                return MobilityDecision(None, reason)
            target = requested if power_dbm[requested] >= cfg.recovery_dbm else strongest
            state.recovery_since = None
            return MobilityDecision(target, recovered=recovering)

        if power_dbm[serving] < cfg.failure_dbm:
            if state.weak_since is None:
                state.weak_since = slot
            if reached(state.weak_since, cfg.failure_timer_s):
                state.candidate = None
                state.weak_since = None
                state.recovery_since = slot
                state.last_handover = None
                if self.interfaces is not None:
                    self.interfaces.cancel(user_id, now)
                return MobilityDecision(None, "radio_link_failure", radio_link_failure=True)
        else:
            state.weak_since = None

        # A newly attached UE is available even when interruption is configured.
        if state.last_handover is not None and not reached(state.last_handover[2], cfg.interruption_s):
            return MobilityDecision(serving, "handover_interruption")

        if (requested == serving or power_dbm[requested] < cfg.failure_dbm
                or (cfg.require_signal_gain
                    and power_dbm[requested] - power_dbm[serving] < cfg.hysteresis_db)):
            state.candidate = None
            if self.interfaces is not None:
                self.interfaces.cancel_preparation(user_id, now)
            return MobilityDecision(serving)
        if state.candidate != requested:
            if self.interfaces is not None:
                self.interfaces.cancel_preparation(user_id, now)
            state.candidate = requested
            state.candidate_since = slot
        if not reached(state.candidate_since, cfg.time_to_trigger_s):
            return MobilityDecision(serving)
        if self.interfaces is not None and not self.interfaces.prepare(user_id, serving, requested, now):
            return MobilityDecision(serving)

        ping_pong = False
        if state.last_handover is not None:
            source, target, previous_slot = state.last_handover
            elapsed = (slot - previous_slot) * self.timestep_s
            ping_pong = source == requested and target == serving and elapsed <= cfg.ping_pong_window_s + 1e-12
        state.last_handover = (serving, requested, slot)
        state.candidate = None
        state.weak_since = None
        reason = "handover_interruption" if cfg.interruption_s else None
        return MobilityDecision(requested, reason, handover=True, ping_pong=ping_pong)
