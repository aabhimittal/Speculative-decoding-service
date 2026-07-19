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
    FINISHED = "finished"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass
class GenParams:
    prompt: str
    max_new_tokens: int = 128
    temperature: float = 0.8
    gamma: int | None = None          # draft tokens per step; None = engine default
    draft: str = "auto"               # draft name, or "auto" for the scheduler,
                                      # or "off" for plain target-only decoding
    seed: int | None = None


@dataclass
class StepRecord:
    proposed: int
    accepted: int
    t: float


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
    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    finished_at: float | None = None

    # engine -> consumer event stream
    events: asyncio.Queue = field(default_factory=asyncio.Queue)

    @property
    def num_generated(self) -> int:
        return len(self.tokens) - len(self.prompt_tokens)

    def stats(self) -> dict:
        proposed = sum(s.proposed for s in self.steps)
        accepted = sum(s.accepted for s in self.steps)
        elapsed = (self.finished_at or time.monotonic()) - (self.started_at or self.created_at)
        return {
            "request_id": self.request_id,
            "domain": self.domain,
            "draft": self.draft_name,
            "generated_tokens": self.num_generated,
            "steps": len(self.steps),
            "proposed_tokens": proposed,
            "accepted_tokens": accepted,
            "acceptance_rate": accepted / proposed if proposed else None,
            "mean_accepted_per_step": accepted / len(self.steps) if self.steps else None,
            "elapsed_s": round(elapsed, 4),
            "tokens_per_s": round(self.num_generated / elapsed, 2) if elapsed > 0 else None,
        }
