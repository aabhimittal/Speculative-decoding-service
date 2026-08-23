"""Acceptance-rate telemetry as a first-class citizen.

Every verification step lands here: per-(draft, domain) EMA + lifetime
aggregates for the heatmap, a bounded ring of raw step events for debugging,
and a fan-out of JSON events to any number of live subscribers (the WebSocket
handlers). Subscription queues are bounded and lossy-on-lag so a slow browser
tab can never back-pressure the decode loop.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class CellStats:
    """One heatmap cell: a (draft, domain) pair."""
    steps: int = 0
    proposed: int = 0
    accepted: int = 0
    ema_acceptance: float | None = None
    cost_units: float = 0.0     # estimated compute spent, in target-pass units
    committed: int = 0          # tokens committed from those steps

    def update(self, proposed: int, accepted: int, alpha: float) -> None:
        self.steps += 1
        self.proposed += proposed
        self.accepted += accepted
        rate = accepted / proposed if proposed else 0.0
        self.ema_acceptance = (
            rate if self.ema_acceptance is None
            else (1 - alpha) * self.ema_acceptance + alpha * rate
        )

    def as_dict(self) -> dict:
        return {
            "steps": self.steps,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "acceptance_rate": self.accepted / self.proposed if self.proposed else None,
            "ema_acceptance": round(self.ema_acceptance, 4)
            if self.ema_acceptance is not None else None,
            # tokens committed per target-pass-equivalent of compute; 1.0 is
            # break-even with not speculating at all
            "speedup": round(self.committed / self.cost_units, 4)
            if self.cost_units > 0 else None,
        }


@dataclass
class Telemetry:
    ema_alpha: float = 0.08
    ring_size: int = 4096
    _cells: dict[tuple[str, str], CellStats] = field(default_factory=dict)
    _events: deque = field(default_factory=lambda: deque(maxlen=4096))
    _subscribers: set[asyncio.Queue] = field(default_factory=set)
    _by_mode: dict[str, int] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)
    total_requests: int = 0
    total_generated: int = 0

    # -- recording ----------------------------------------------------------
    def record_step(self, *, request_id: str, draft: str, domain: str,
                    proposed: int, accepted: int, mode: str = "chain",
                    nodes: int = 0, cost_units: float | None = None) -> None:
        cell = self._cells.setdefault((draft, domain), CellStats())
        cell.update(proposed, accepted, self.ema_alpha)
        if cost_units:
            cell.cost_units += cost_units
            cell.committed += accepted + 1
        self._by_mode[mode] = self._by_mode.get(mode, 0) + 1
        event = {
            "type": "step",
            "t": time.time(),
            "request_id": request_id,
            "draft": draft,
            "domain": domain,
            "proposed": proposed,
            "accepted": accepted,
            "mode": mode,
            "nodes": nodes,
            "ema_acceptance": round(cell.ema_acceptance, 4),
        }
        self._events.append(event)
        self._publish(event)

    def record_request(self, event_type: str, payload: dict) -> None:
        if event_type == "request_start":
            self.total_requests += 1
        if event_type == "request_end":
            self.total_generated += payload.get("generated_tokens") or 0
        self._publish({"type": event_type, "t": time.time(), **payload})

    # -- pub/sub ------------------------------------------------------------
    def subscribe(self, maxsize: int = 512) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def _publish(self, event: dict) -> None:
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # lossy by design: drop oldest, keep the stream live
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except asyncio.QueueEmpty:
                    pass

    # -- snapshots ----------------------------------------------------------
    def heatmap(self) -> dict:
        """draft -> domain -> cell stats (the heatmap's data model)."""
        out: dict[str, dict] = {}
        for (draft, domain), cell in self._cells.items():
            out.setdefault(draft, {})[domain] = cell.as_dict()
        return out

    def snapshot(self) -> dict:
        return {
            "uptime_s": round(time.time() - self.started_at, 1),
            "total_requests": self.total_requests,
            "total_generated_tokens": self.total_generated,
            "steps_by_mode": dict(self._by_mode),
            "heatmap": self.heatmap(),
        }

    def recent_events(self, limit: int = 100) -> list[dict]:
        return list(self._events)[-limit:]
