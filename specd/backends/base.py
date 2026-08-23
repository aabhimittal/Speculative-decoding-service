"""Backend interface: one target model plus a pool of draft candidates.

The engine only speaks this interface, so backends decide how models are
hosted (in-process numpy simulation, HF/torch, or a remote worker fleet).

KV-cache contract
-----------------
Both target and drafts are stateful per sequence: `*_extend` calls append to
that sequence's cache, and `truncate(seq_id, length)` rolls a cache back to
`length` tokens after speculative tokens are rejected. `free(seq_id)` drops
all caches for a finished sequence. Because the draft is swappable *per
request*, draft caches are keyed by (seq_id, draft_name); switching drafts
mid-conversation only costs a prefill on the new draft.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class DraftSpec:
    """A draft candidate in the pool."""

    name: str
    # relative per-token forward cost vs the target model (target == 1.0);
    # used by the scheduler to trade acceptance rate against draft overhead
    cost: float = 0.15
    description: str = ""
    meta: dict = field(default_factory=dict)


class ModelBackend(ABC):
    """A target model + pool of drafts with per-sequence KV state."""

    @abstractmethod
    def tokenize(self, text: str) -> list[int]: ...

    @abstractmethod
    def detokenize(self, token_ids: list[int]) -> str: ...

    @property
    @abstractmethod
    def eos_token_id(self) -> int: ...

    @property
    @abstractmethod
    def vocab_size(self) -> int: ...

    @abstractmethod
    def list_drafts(self) -> list[DraftSpec]: ...

    def note_sequence(self, seq_id: str, meta: dict) -> None:
        """Optional hint channel (e.g. classified domain) set at admission."""

    # -- draft side ---------------------------------------------------------
    @abstractmethod
    def draft_extend(
        self, draft: str, seq_id: str, token_ids: list[int], temperature: float
    ) -> np.ndarray:
        """Append `token_ids` to the draft KV cache for `seq_id`; return the
        next-token distribution (vocab_size,) after the last token."""

    # -- target side --------------------------------------------------------
    @abstractmethod
    def target_extend(
        self, seq_id: str, token_ids: list[int], temperature: float
    ) -> np.ndarray:
        """Append `token_ids` to the target KV cache for `seq_id`; return
        next-token distributions (len(token_ids), vocab_size), one per
        position. This is the batched verification pass: γ+1 distributions
        come back from a single call."""

    # -- tree speculation (optional capability) -----------------------------
    @property
    def supports_tree(self) -> bool:
        """True if this backend can evaluate branching candidate trees."""
        return False

    def draft_dist_at(self, draft: str, seq_id: str, path: list[int],
                      temperature: float) -> np.ndarray:
        """Draft distribution at `committed_context + path`, WITHOUT committing
        `path` to the cache. Tree building walks many sibling branches off the
        same context, so this must be side-effect free."""
        raise NotImplementedError

    def target_tree_dists(self, seq_id: str, delta: list[int],
                          paths: list[list[int]], temperature: float):
        """Commit `delta` to the target cache, then return
        `(rows_for_delta, [dist_at(context + path) for path in paths])`.

        A backend with a tree-attention kernel serves every path from one
        forward using a mask built from the tree's parent vector; without one,
        evaluating paths separately is correct but loses the batching win.
        """
        raise NotImplementedError

    # -- cache management ---------------------------------------------------
    @abstractmethod
    def truncate(self, seq_id: str, length: int) -> None:
        """Roll every cache for `seq_id` back to the first `length` tokens."""

    @abstractmethod
    def free(self, seq_id: str) -> None:
        """Release all state for a finished sequence."""
