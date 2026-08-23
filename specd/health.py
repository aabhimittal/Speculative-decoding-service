"""Draft health: circuit breaking and fallback.

A draft pool in production is not static or trustworthy. A model can be
swapped behind a name, a quantized build can regress, a remote draft worker
can start throwing — and because a bad draft still produces *correct* output
(the target verifies everything), the only symptom is silently collapsing
throughput. Acceptance rate is therefore both the quality signal and the
health signal.

Each draft gets a circuit breaker over a rolling window:

    CLOSED     normal; serving traffic
    OPEN       tripped by error rate or acceptance floor; excluded from
               "auto" selection and replaced by the fallback draft
    HALF_OPEN  after a cooldown, a limited number of probe requests decide
               whether it closes again or re-opens

The acceptance floor is deliberately low. It is not "is this the best draft"
— that is the scheduler's job — it is "is this draft actively wasting the
target's time", i.e. worse than not speculating at all.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class DraftHealth:
    state: BreakerState = BreakerState.CLOSED
    opened_at: float | None = None
    probes_left: int = 0
    consecutive_errors: int = 0
    trips: int = 0
    window: deque = field(default_factory=lambda: deque(maxlen=64))  # (accepted, proposed)
    errors: deque = field(default_factory=lambda: deque(maxlen=64))  # bools

    @property
    def acceptance(self) -> float | None:
        prop = sum(p for _, p in self.window)
        return sum(a for a, _ in self.window) / prop if prop else None

    @property
    def error_rate(self) -> float | None:
        return sum(self.errors) / len(self.errors) if self.errors else None


@dataclass
class HealthMonitor:
    acceptance_floor: float = 0.05      # below this, speculation is a net loss
    error_rate_ceiling: float = 0.25
    min_window: int = 16                # samples before acceptance can trip it
    consecutive_error_trip: int = 3
    cooldown_s: float = 30.0
    probes: int = 4                     # half-open probes before deciding
    _health: dict[str, DraftHealth] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _clock: object = time.monotonic     # injectable for tests

    def _entry(self, draft: str) -> DraftHealth:
        return self._health.setdefault(draft, DraftHealth())

    # -- state queries ------------------------------------------------------
    def available(self, draft: str) -> bool:
        """True if the draft may serve a request right now."""
        with self._lock:
            h = self._entry(draft)
            if h.state is BreakerState.OPEN:
                if self._clock() - (h.opened_at or 0) >= self.cooldown_s:
                    h.state = BreakerState.HALF_OPEN
                    h.probes_left = self.probes
                    h.window.clear()
                    h.errors.clear()
                    return True
                return False
            return True

    def filter_pool(self, names: list[str]) -> list[str]:
        """Healthy subset, never empty: if everything is open, return all so
        the service degrades to 'speculate badly' rather than 'stop serving'."""
        healthy = [n for n in names if self.available(n)]
        return healthy or list(names)

    # -- feedback -----------------------------------------------------------
    def record_step(self, draft: str, proposed: int, accepted: int) -> None:
        with self._lock:
            h = self._entry(draft)
            h.window.append((accepted, proposed))
            h.errors.append(False)
            h.consecutive_errors = 0
            self._evaluate(h)

    def record_error(self, draft: str) -> None:
        with self._lock:
            h = self._entry(draft)
            h.errors.append(True)
            h.consecutive_errors += 1
            self._evaluate(h)

    def _evaluate(self, h: DraftHealth) -> None:
        """Caller holds the lock."""
        bad = False
        if h.consecutive_errors >= self.consecutive_error_trip:
            bad = True
        elif len(h.errors) >= self.min_window and (h.error_rate or 0) > self.error_rate_ceiling:
            bad = True
        elif len(h.window) >= self.min_window:
            acc = h.acceptance
            if acc is not None and acc < self.acceptance_floor:
                bad = True

        if h.state is BreakerState.HALF_OPEN:
            h.probes_left -= 1
            if bad:
                self._trip(h)
            elif h.probes_left <= 0:
                h.state = BreakerState.CLOSED
                h.opened_at = None
        elif h.state is BreakerState.CLOSED and bad:
            self._trip(h)

    def _trip(self, h: DraftHealth) -> None:
        h.state = BreakerState.OPEN
        h.opened_at = self._clock()
        h.trips += 1
        h.probes_left = 0

    def reset(self, draft: str) -> None:
        with self._lock:
            self._health[draft] = DraftHealth()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                name: {
                    "state": h.state.value,
                    "acceptance": round(h.acceptance, 4) if h.acceptance is not None else None,
                    "error_rate": h.error_rate,
                    "samples": len(h.window),
                    "trips": h.trips,
                }
                for name, h in self._health.items()
            }
