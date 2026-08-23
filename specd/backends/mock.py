"""Deterministic simulation backend.

Runs the full serving stack — continuous batching, KV bookkeeping, rejection
sampling, telemetry — without GPUs. The target and every draft share a
"semantic" logit stream derived from the sequence context; each draft mixes
that stream with its own noise at a per-domain *affinity*. High affinity in a
domain ⇒ the draft's distribution tracks the target's ⇒ high acceptance rate
there. That gives the scheduler a real signal to learn from and makes tests
reproducible (fixed seeds end to end).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from specd.backends.base import DraftSpec, ModelBackend

VOCAB_SIZE = 512
EOS_ID = 0
_CTX_WINDOW = 8  # logits depend on the last N tokens


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / max(temperature, 1e-4)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _ctx_logits(seed: int, ctx: tuple[int, ...]) -> np.ndarray:
    """Deterministic pseudo-logits for a context under a model seed."""
    h = hashlib.blake2b(repr((seed, ctx)).encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(h, "big"))
    logits = rng.standard_normal(VOCAB_SIZE) * 2.0
    logits[EOS_ID] -= 1.0  # keep eos rare but possible
    return logits


@dataclass
class MockDraft:
    spec: DraftSpec
    seed: int
    # domain -> affinity in [0, 1]: how closely this draft tracks the target
    affinity: dict[str, float] = field(default_factory=dict)
    default_affinity: float = 0.5

    def affinity_for(self, domain: str) -> float:
        return self.affinity.get(domain, self.default_affinity)


DEFAULT_POOL: list[MockDraft] = [
    MockDraft(
        DraftSpec("draft-code-1b", cost=0.18, description="code-specialized 1B draft"),
        seed=11,
        affinity={"code": 0.93, "math": 0.62, "science": 0.55, "chat": 0.50,
                  "general": 0.55, "multilingual": 0.40},
    ),
    MockDraft(
        DraftSpec("draft-math-1b", cost=0.18, description="math-specialized 1B draft"),
        seed=12,
        affinity={"math": 0.92, "code": 0.60, "science": 0.65, "chat": 0.48,
                  "general": 0.52, "multilingual": 0.40},
    ),
    MockDraft(
        DraftSpec("draft-chat-350m", cost=0.08, description="conversational 350M draft"),
        seed=13,
        affinity={"chat": 0.88, "general": 0.72, "science": 0.50, "code": 0.42,
                  "math": 0.42, "multilingual": 0.48},
    ),
    MockDraft(
        DraftSpec("draft-tiny-68m", cost=0.03, description="tiny 68M draft, cheap everywhere"),
        seed=14,
        affinity={},
        default_affinity=0.44,
    ),
    MockDraft(
        DraftSpec("draft-general-2b", cost=0.35, description="strong generalist 2B draft"),
        seed=15,
        affinity={"code": 0.78, "math": 0.78, "science": 0.78, "chat": 0.78,
                  "general": 0.78, "multilingual": 0.75},
    ),
]

_WORDS = [f"tok{i}" for i in range(VOCAB_SIZE)]
_WORDS[EOS_ID] = "<eos>"


class MockBackend(ModelBackend):
    """In-process simulated target + draft pool with real KV semantics."""

    def __init__(self, drafts: list[MockDraft] | None = None, target_seed: int = 0):
        self.target_seed = target_seed
        self._drafts: dict[str, MockDraft] = {
            d.spec.name: d for d in (drafts if drafts is not None else DEFAULT_POOL)
        }
        # KV caches: token history per (kind, seq_id[, draft])
        self._target_kv: dict[str, list[int]] = {}
        self._draft_kv: dict[tuple[str, str], list[int]] = {}
        self._seq_meta: dict[str, dict] = {}

    # -- tokenizer ----------------------------------------------------------
    def tokenize(self, text: str) -> list[int]:
        ids = []
        for word in text.split():
            h = hashlib.blake2b(word.encode(), digest_size=4).digest()
            ids.append(1 + int.from_bytes(h, "big") % (VOCAB_SIZE - 1))
        return ids or [1]

    def detokenize(self, token_ids: list[int]) -> str:
        return " ".join(_WORDS[t] for t in token_ids)

    @property
    def eos_token_id(self) -> int:
        return EOS_ID

    @property
    def vocab_size(self) -> int:
        return VOCAB_SIZE

    # -- pool management ----------------------------------------------------
    def list_drafts(self) -> list[DraftSpec]:
        return [d.spec for d in self._drafts.values()]

    def register_draft(self, draft: MockDraft) -> None:
        self._drafts[draft.spec.name] = draft

    def remove_draft(self, name: str) -> None:
        self._drafts.pop(name, None)
        for key in [k for k in self._draft_kv if k[1] == name]:
            del self._draft_kv[key]

    def note_sequence(self, seq_id: str, meta: dict) -> None:
        self._seq_meta.setdefault(seq_id, {}).update(meta)

    # -- distributions ------------------------------------------------------
    def _dist(self, ctx: list[int], affinity: float,
              draft_seed: int, temperature: float) -> np.ndarray:
        tail = tuple(ctx[-_CTX_WINDOW:])
        base = _ctx_logits(self.target_seed, tail)
        if affinity >= 1.0:
            logits = base
        else:
            noise = _ctx_logits(draft_seed, tail)
            logits = affinity * base + (1.0 - affinity) * noise
        return _softmax(logits, temperature)

    def draft_extend(self, draft: str, seq_id: str, token_ids: list[int],
                     temperature: float) -> np.ndarray:
        d = self._drafts[draft]
        kv = self._draft_kv.setdefault((seq_id, draft), [])
        kv.extend(token_ids)
        domain = self._seq_meta.get(seq_id, {}).get("domain", "general")
        return self._dist(kv, d.affinity_for(domain), d.seed, temperature)

    def target_extend(self, seq_id: str, token_ids: list[int],
                      temperature: float) -> np.ndarray:
        kv = self._target_kv.setdefault(seq_id, [])
        out = np.empty((len(token_ids), VOCAB_SIZE))
        for i, tok in enumerate(token_ids):
            kv.append(tok)
            out[i] = self._dist(kv, 1.0, self.target_seed, temperature)
        return out

    # -- tree speculation ---------------------------------------------------
    @property
    def supports_tree(self) -> bool:
        return True

    def draft_dist_at(self, draft: str, seq_id: str, path: list[int],
                      temperature: float) -> np.ndarray:
        d = self._drafts[draft]
        kv = self._draft_kv.setdefault((seq_id, draft), [])
        domain = self._seq_meta.get(seq_id, {}).get("domain", "general")
        return self._dist(kv + path, d.affinity_for(domain), d.seed, temperature)

    def target_tree_dists(self, seq_id: str, delta: list[int],
                          paths: list[list[int]], temperature: float):
        rows = self.target_extend(seq_id, delta, temperature) if delta else np.empty((0, VOCAB_SIZE))
        kv = self._target_kv.setdefault(seq_id, [])
        dists = [self._dist(kv + p, 1.0, self.target_seed, temperature) for p in paths]
        return rows, dists

    # -- cache management ---------------------------------------------------
    def truncate(self, seq_id: str, length: int) -> None:
        if seq_id in self._target_kv:
            del self._target_kv[seq_id][length:]
        for (sid, _), kv in self._draft_kv.items():
            if sid == seq_id:
                del kv[length:]

    def free(self, seq_id: str) -> None:
        self._target_kv.pop(seq_id, None)
        for key in [k for k in self._draft_kv if k[0] == seq_id]:
            del self._draft_kv[key]
        self._seq_meta.pop(seq_id, None)

    # -- introspection (used by tests) -------------------------------------
    def kv_len(self, seq_id: str) -> int:
        return len(self._target_kv.get(seq_id, []))
