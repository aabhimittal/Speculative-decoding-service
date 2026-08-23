"""KV budget accounting, admission control, and preemption.

Speculative decoding roughly doubles the KV footprint per sequence — the
target's cache plus one cache per draft the sequence has touched — and a
γ-token proposal transiently needs γ more slots than the sequence has
committed. A serving layer that ignores this either over-admits and dies on
an allocator failure mid-step, or under-admits and leaves the accelerator
idle. This module makes the budget explicit and enforceable.

Accounting is in blocks (paged-attention style): a sequence of n tokens holds
ceil(n / block_size) blocks per live cache. Admission is gated on the
worst-case reservation for one step (committed + γ + 1). When the pool is
exhausted, the newest, lowest-priority running sequence is *preempted*: its
caches are freed and it returns to the waiting queue, to be re-prefilled when
capacity frees up. That is the standard recompute-based preemption policy —
it costs a prefill but bounds memory strictly, and preferring the newest
victim preserves the progress of older requests instead of spreading the pain.

Prefix sharing: sequences whose prompts share a leading block hash can share
those blocks. Here it is accounted (so the budget reflects real occupancy) and
reported through telemetry; a paged backend wires the same hashes to physical
block reuse.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field


def block_count(tokens: int, block_size: int) -> int:
    return (tokens + block_size - 1) // block_size


def prefix_hashes(token_ids: list[int], block_size: int) -> list[str]:
    """Rolling hash per full block, each covering all tokens up to its end —
    so two prompts share a hash exactly while their token prefixes agree."""
    out, h = [], hashlib.blake2b(digest_size=8)
    for i in range(0, len(token_ids) - block_size + 1, block_size):
        h = h.copy()
        h.update(bytes(str(token_ids[i:i + block_size]), "utf-8"))
        out.append(h.hexdigest())
    return out


@dataclass
class SeqAllocation:
    seq_id: str
    blocks: int = 0
    shared: int = 0             # blocks satisfied by an existing prefix
    caches: int = 1             # target cache + one per draft touched
    priority: int = 0
    admitted_seq: int = 0       # monotonic admission order (newest = largest)


@dataclass
class KVBudget:
    """Block-level KV accounting with admission control and preemption."""

    total_blocks: int = 4096
    block_size: int = 16
    enabled: bool = True
    _alloc: dict[str, SeqAllocation] = field(default_factory=dict)
    _prefix_refs: dict[str, int] = field(default_factory=dict)
    _counter: int = 0
    _lock: threading.RLock = field(default_factory=threading.RLock)
    preemptions: int = 0
    shared_blocks_saved: int = 0

    # -- accounting ---------------------------------------------------------
    @property
    def used_blocks(self) -> int:
        with self._lock:
            return sum(a.blocks * a.caches - a.shared for a in self._alloc.values())

    @property
    def free_blocks(self) -> int:
        return max(self.total_blocks - self.used_blocks, 0)

    def need(self, tokens: int, caches: int = 2) -> int:
        return block_count(tokens, self.block_size) * caches

    # -- admission ----------------------------------------------------------
    def can_admit(self, tokens: int, caches: int = 2) -> bool:
        if not self.enabled:
            return True
        return self.need(tokens, caches) <= self.free_blocks

    def admit(self, seq_id: str, token_ids: list[int], priority: int = 0,
              caches: int = 2) -> SeqAllocation:
        with self._lock:
            self._counter += 1
            shared = 0
            for h in prefix_hashes(token_ids, self.block_size):
                if self._prefix_refs.get(h):
                    shared += 1
                self._prefix_refs[h] = self._prefix_refs.get(h, 0) + 1
            self.shared_blocks_saved += shared
            alloc = SeqAllocation(
                seq_id=seq_id,
                blocks=block_count(len(token_ids), self.block_size),
                shared=shared, caches=caches, priority=priority,
                admitted_seq=self._counter,
            )
            alloc._hashes = prefix_hashes(token_ids, self.block_size)  # type: ignore[attr-defined]
            self._alloc[seq_id] = alloc
            return alloc

    def grow(self, seq_id: str, tokens: int) -> None:
        with self._lock:
            alloc = self._alloc.get(seq_id)
            if alloc is not None:
                alloc.blocks = block_count(tokens, self.block_size)

    def touch_draft(self, seq_id: str) -> None:
        """Record that this sequence now holds one more draft cache."""
        with self._lock:
            alloc = self._alloc.get(seq_id)
            if alloc is not None:
                alloc.caches += 1

    def release(self, seq_id: str) -> None:
        with self._lock:
            alloc = self._alloc.pop(seq_id, None)
            if alloc is None:
                return
            for h in getattr(alloc, "_hashes", []):
                left = self._prefix_refs.get(h, 1) - 1
                if left <= 0:
                    self._prefix_refs.pop(h, None)
                else:
                    self._prefix_refs[h] = left

    # -- preemption ---------------------------------------------------------
    def pick_victim(self, exclude: set[str] | None = None) -> str | None:
        """Newest, lowest-priority sequence — the one with the least to lose."""
        exclude = exclude or set()
        with self._lock:
            candidates = [a for sid, a in self._alloc.items() if sid not in exclude]
            if not candidates:
                return None
            victim = max(candidates, key=lambda a: (-a.priority, a.admitted_seq))
            return victim.seq_id

    def preempt(self, seq_id: str) -> None:
        self.release(seq_id)
        with self._lock:
            self.preemptions += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "total_blocks": self.total_blocks,
                "block_size": self.block_size,
                "used_blocks": self.used_blocks,
                "free_blocks": self.free_blocks,
                "sequences": len(self._alloc),
                "preemptions": self.preemptions,
                "shared_blocks_saved": self.shared_blocks_saved,
                "unique_prefix_blocks": len(self._prefix_refs),
            }
