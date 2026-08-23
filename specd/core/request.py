"""Request/sequence state tracked by the engine."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


class SeqStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    EXPIRED = "expired"        # deadline passed before or during service
    REJECTED = "rejected"      # never admitted (queue full / no capacity)
    ERROR = "error"


class SpecMode(str, Enum):
    CHAIN = "chain"            # one γ-token line per step
    TREE = "tree"              # branching candidate tree per step
    AUTO = "auto"              # let the scheduler pick the shape
    OFF = "off"                # target-only decoding (baseline)


@dataclass
class GenParams:
    prompt: str
    max_new_tokens: int = 128
    temperature: float = 0.8
    gamma: int | None = None          # draft tokens per step; None = engine default
    draft: str = "auto"               # draft name, or "auto" for the scheduler,
                                      # or "off" for plain target-only decoding
    seed: int | None = None
    mode: str = "chain"               # "chain" | "tree" | "auto" (scheduler picks)
    tree_widths: tuple[int, ...] | None = None   # overrides the engine default
    priority: int = 0                 # higher is served first and preempted last
    deadline_s: float | None = None   # wall-clock budget from submission


@dataclass
class StepRecord:
    proposed: int          # tokens the draft speculated on this step
    accepted: int          # tokens the target kept
    t: float
    cost_units: float = 0.0    # estimated compute, in target-pass units
    nodes: int = 0             # tree nodes drafted (0 for chain)
    verified: int = 0          # target positions consumed


@dataclass
class Sequence:
    params: GenParams
    request_id: str = field(default_factory=lambda: f"req-{uuid.uuid4().hex[:12]}")
    status: SeqStatus = SeqStatus.WAITING
    domain: str = "general"
    draft_name: str | None = None     # resolved draft ("off" -> None)

    prompt_tokens: list[int] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)       # committed: prompt + output
    target_cache_len: int = 0
    draft_cache_len: dict[str, int] = field(default_factory=dict)

    steps: list[StepRecord] = field(default_factory=list)
    mode: str = "chain"
    preemptions: int = 0
    error: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    finished_at: float | None = None

    # engine -> consumer event stream
    events: asyncio.Queue = field(default_factory=asyncio.Queue)

    @property
    def num_generated(self) -> int:
        return len(self.tokens) - len(self.prompt_tokens)

    @property
    def expired(self) -> bool:
        if self.params.deadline_s is None:
            return False
        return time.monotonic() - self.created_at > self.params.deadline_s

    def reset_caches(self) -> None:
        """Forget cache bookkeeping after preemption; committed tokens stay,
        so resuming is a re-prefill rather than a restart."""
        self.target_cache_len = 0
        self.draft_cache_len.clear()

    def stats(self) -> dict:
        proposed = sum(s.proposed for s in self.steps)
        accepted = sum(s.accepted for s in self.steps)
        elapsed = (self.finished_at or time.monotonic()) - (self.started_at or self.created_at)
        return {
            "request_id": self.request_id,
            "domain": self.domain,
            "draft": self.draft_name,
            "mode": self.mode,
            "preemptions": self.preemptions,
            "generated_tokens": self.num_generated,
            "steps": len(self.steps),
            "proposed_tokens": proposed,
            "accepted_tokens": accepted,
            "acceptance_rate": accepted / proposed if proposed else None,
            "mean_accepted_per_step": accepted / len(self.steps) if self.steps else None,
            "elapsed_s": round(elapsed, 4),
            "tokens_per_s": round(self.num_generated / elapsed, 2) if elapsed > 0 else None,
            "queue_wait_s": round((self.started_at or self.created_at) - self.created_at, 4),
            "estimated_speedup": self._speedup(),
            "error": self.error,
        }

    def _speedup(self) -> float | None:
        """Tokens committed per unit of estimated compute vs target-only
        decoding, which commits exactly one token per target pass."""
        cost = sum(s.cost_units for s in self.steps)
        if cost <= 0:
            return None
        return round(self.num_generated / cost, 4)
