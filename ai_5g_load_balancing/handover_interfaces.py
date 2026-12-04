"""Simulated-time Xn and N2 handover transactions."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import isfinite
from random import Random
from typing import Callable

from .interfaces import InterfaceLink


@dataclass(frozen=True)
class HandoverInterfaceConfig:
    mode: str = "auto"
    xn_pairs: tuple[tuple[int, int], ...] | None = None
    xn_delay_ms: float = 10
    n2_delay_ms: float = 20
    jitter_ms: float = 0
    loss_probability: float = 0
    timeout_s: float = .3
    retry_wait_s: float = .2
    target_load_limit: float | None = None
    seed: int = 42

    def __post_init__(self):
        if self.mode not in {"auto", "xn", "n2"}:
            raise ValueError("handover interface mode must be auto, xn, or n2")
        for value in (self.xn_delay_ms, self.n2_delay_ms, self.jitter_ms, self.retry_wait_s):
            if not isfinite(value) or value < 0:
                raise ValueError("interface delays, jitter, and retry wait must be finite and nonnegative")
        if not isfinite(self.timeout_s) or self.timeout_s <= 0 or not 0 <= self.loss_probability <= 1:
            raise ValueError("interface timeout must be positive and loss probability must be in [0, 1]")
        if self.target_load_limit is not None and (
            not isfinite(self.target_load_limit) or self.target_load_limit < 0
        ):
            raise ValueError("target load limit must be finite and nonnegative")
        if self.xn_pairs is not None and any(len(pair) != 2 or pair[0] == pair[1] for pair in self.xn_pairs):
            raise ValueError("Xn links must join two distinct nodes")


_PREPARATION = {
    "xn": (
        ("HANDOVER REQUEST", "source", "target"),
        ("HANDOVER REQUEST ACKNOWLEDGE", "target", "source"),
    ),
    "n2": (
        ("HANDOVER REQUIRED", "source", "amf"),
        ("HANDOVER REQUEST", "amf", "target"),
        ("HANDOVER REQUEST ACKNOWLEDGE", "target", "amf"),
        ("HANDOVER COMMAND", "amf", "source"),
    ),
}
_FOLLOWUP = {
    "xn": (
        ("PATH SWITCH REQUEST", "target", "amf"),
        ("PATH SWITCH REQUEST ACKNOWLEDGE", "amf", "target"),
    ),
    "n2": (("HANDOVER NOTIFY", "target", "amf"),),
}
_REJECTION = {
    "xn": (("HANDOVER PREPARATION FAILURE", "target", "source"),),
    "n2": (
        ("HANDOVER FAILURE", "target", "amf"),
        ("HANDOVER PREPARATION FAILURE", "amf", "source"),
    ),
}


@dataclass
class _Transaction:
    user: int
    source: int
    target: int
    route: str
    phase: str = "preparation"
    index: int = 0
    rejecting: bool = False


class HandoverInterfaces:
    """Track signaling separately from the UE's radio interruption."""

    def __init__(self, config: HandoverInterfaceConfig,
                 target_load: Callable[[int], float] | None = None):
        self.config = config
        self.target_load = target_load
        self.links = {
            "xn": InterfaceLink("Xn-C", config.xn_delay_ms, config.jitter_ms, config.loss_probability),
            "n2": InterfaceLink("N2", config.n2_delay_ms, config.jitter_ms, config.loss_probability),
        }
        self.xn_pairs = (None if config.xn_pairs is None else {frozenset(pair) for pair in config.xn_pairs})
        self.reset()

    def reset(self):
        self.events: list[dict] = []
        self._queue: list[tuple[float, int, int, str]] = []
        self._transactions: dict[int, _Transaction] = {}
        self._preparations: dict[int, int] = {}
        self._followups: dict[int, int] = {}
        self._retry_after: dict[int, float] = {}
        self._ids = count()
        self._ordering = count()
        self._rng = Random(self.config.seed)

    def _record(self, time_s: float, identifier: int, state: _Transaction, event: str, **fields):
        self.events.append({
            "time_s": time_s, "transaction": identifier, "ue_id": state.user,
            "source_cell": state.source, "target_cell": state.target,
            "route": state.route, "phase": state.phase, "event": event, **fields,
        })

    def _schedule(self, time_s: float, identifier: int, event: str):
        heappush(self._queue, (time_s, next(self._ordering), identifier, event))

    def _sequence(self, state: _Transaction):
        if state.rejecting:
            return _REJECTION[state.route]
        sequence = _PREPARATION if state.phase == "preparation" else _FOLLOWUP
        return sequence[state.route]

    def _record_message(self, now: float, identifier: int, state: _Transaction, event: str):
        name, sender, recipient = self._sequence(state)[state.index]
        link = "Xn-C" if state.route == "xn" and state.phase == "preparation" else "N2"
        self._record(now, identifier, state, event, interface=link, message=name,
                     sender=sender, recipient=recipient)

    def _transmit(self, now: float, identifier: int, state: _Transaction):
        link = state.route if state.phase == "preparation" else "n2"
        delay = self.links[link].sample_delay_s(self._rng)
        self._record_message(now, identifier, state, "message_sent")
        if delay is None:
            self._record_message(now, identifier, state, "message_lost")
        else:
            self._schedule(now + delay, identifier, "delivery")

    def _finish(self, now: float, identifier: int, state: _Transaction, event: str):
        self._record(now, identifier, state, event)
        if state.phase == "preparation":
            del self._preparations[state.user]
            if event in {"timed_out", "rejected", "unavailable"}:
                self._retry_after[state.user] = now + self.config.retry_wait_s
        else:
            del self._followups[state.user]
        del self._transactions[identifier]

    def advance(self, now: float):
        """Deliver events up to the current radio slot, in simulated-time order."""
        while self._queue and self._queue[0][0] <= now + 1e-12:
            when, _, identifier, event = heappop(self._queue)
            state = self._transactions.get(identifier)
            if state is None:
                continue
            if event == "timeout":
                if state.phase in {"preparation", "followup"}:
                    self._finish(when, identifier, state, "timed_out")
                continue
            self._record_message(when, identifier, state, "message_delivered")
            message, _, recipient = self._sequence(state)[state.index]
            limit = self.config.target_load_limit
            if (state.phase == "preparation" and message == "HANDOVER REQUEST"
                    and recipient == "target" and limit is not None and self.target_load is not None
                    and self.target_load(state.target) > limit):
                state.rejecting = True
                state.index = 0
                self._transmit(when, identifier, state)
                continue
            state.index += 1
            if state.index < len(self._sequence(state)):
                self._transmit(when, identifier, state)
            elif state.rejecting:
                self._finish(when, identifier, state, "rejected")
            elif state.phase == "preparation":
                self._record(when, identifier, state, "prepared")
                state.phase = "prepared"
            else:
                self._finish(when, identifier, state, "path_switch_acknowledged"
                             if state.route == "xn" else "handover_notified")

    def prepare(self, user: int, source: int, target: int, now: float) -> bool:
        """Request preparation and report whether this target has admitted the UE."""
        identifier = self._preparations.get(user)
        if identifier is not None:
            state = self._transactions[identifier]
            if (state.source, state.target) == (source, target):
                return state.phase == "prepared"
            self.cancel_preparation(user, now)
        if now < self._retry_after.get(user, 0):
            return False
        xn_available = self.xn_pairs is None or frozenset((source, target)) in self.xn_pairs
        route = self.config.mode
        if route == "auto":
            route = "xn" if xn_available else "n2"
        identifier = next(self._ids)
        state = self._transactions[identifier] = _Transaction(user, source, target, route)
        self._preparations[user] = identifier
        self._record(now, identifier, state, "preparation_started")
        if route == "xn" and not xn_available:
            self._finish(now, identifier, state, "unavailable")
            return False
        self._schedule(now + self.config.timeout_s, identifier, "timeout")
        self._transmit(now, identifier, state)
        self.advance(now)
        return state.phase == "prepared"

    def cancel_preparation(self, user: int, now: float):
        identifier = self._preparations.pop(user, None)
        if identifier is not None:
            state = self._transactions.pop(identifier)
            self._record(now, identifier, state, "cancelled")

    def cancel(self, user: int, now: float):
        self.cancel_preparation(user, now)
        identifier = self._followups.get(user)
        if identifier is not None:
            self._finish(now, identifier, self._transactions[identifier], "cancelled")
        self._retry_after.pop(user, None)

    def radio_switched(self, user: int, now: float):
        identifier = self._preparations.pop(user)
        state = self._transactions[identifier]
        # A newer radio switch supersedes an unfinished notification from
        # the previous target. Late messages cannot complete the old switch.
        old = self._followups.get(user)
        if old is not None:
            self._finish(now, old, self._transactions[old], "cancelled")
        self._followups[user] = identifier
        state.phase = "radio_switch"
        self._record(now, identifier, state, "radio_switched")

    def radio_service_resumed(self, user: int, now: float):
        identifier = self._followups.get(user)
        if identifier is None:
            return
        state = self._transactions[identifier]
        if state.phase == "radio_switch":
            # Use a new identity so an old preparation deadline cannot
            # time out the follow-up procedure.
            del self._transactions[identifier]
            followup = next(self._ids)
            self._followups[user] = followup
            self._transactions[followup] = state
            state.phase, state.index = "followup", 0
            self._record(now, followup, state, "followup_started", preparation=identifier)
            self._schedule(now + self.config.timeout_s, followup, "timeout")
            self._transmit(now, followup, state)
