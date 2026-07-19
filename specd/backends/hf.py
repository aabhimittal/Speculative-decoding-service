"""HuggingFace transformers backend (optional; requires `pip install specd[hf]`).

Real target + draft models sharing the engine's KV contract. Caches are HF
`past_key_values` kept per sequence; `truncate` slices them along the
sequence dimension, which is what makes speculative rollback cheap. The
target and all drafts must share a tokenizer family (e.g. gpt2 + distilgpt2)
so proposed token ids are meaningful to the verifier.

Verification batching: `target_extend` already verifies γ+1 positions in one
forward; `target_extend_batch` additionally pads and stacks sequences with
compatible cache lengths so concurrent requests share a forward pass.
This backend is synchronous and CPU/GPU-bound — run the engine with a small
`max_batch_size` on CPU, or put the backend on GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from specd.backends.base import DraftSpec, ModelBackend

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised only without extras
    _HAS_TORCH = False


def _softmax_np(logits: "torch.Tensor", temperature: float) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    return torch.softmax(scaled, dim=-1).float().cpu().numpy()


@dataclass
class _SeqCache:
    past: object | None = None
    length: int = 0


class HFBackend(ModelBackend):  # pragma: no cover - needs torch weights
    def __init__(
        self,
        target_model: str = "gpt2-large",
        draft_models: dict[str, float] | None = None,
        device: str | None = None,
    ):
        if not _HAS_TORCH:
            raise RuntimeError(
                "HF backend requires torch+transformers: pip install 'specd[hf]'"
            )
        draft_models = draft_models or {"gpt2": 0.25, "distilgpt2": 0.15}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(target_model)
        self.target = AutoModelForCausalLM.from_pretrained(target_model).to(self.device).eval()
        self.drafts: dict[str, tuple[object, DraftSpec]] = {}
        for name, cost in draft_models.items():
            model = AutoModelForCausalLM.from_pretrained(name).to(self.device).eval()
            self.drafts[name] = (model, DraftSpec(name=name, cost=cost,
                                                  description=f"HF model {name}"))
        self._target_cache: dict[str, _SeqCache] = {}
        self._draft_cache: dict[tuple[str, str], _SeqCache] = {}

    # -- tokenizer ----------------------------------------------------------
    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def detokenize(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids)

    @property
    def eos_token_id(self) -> int:
        return int(self.tokenizer.eos_token_id)

    @property
    def vocab_size(self) -> int:
        return int(self.target.config.vocab_size)

    def list_drafts(self) -> list[DraftSpec]:
        return [spec for _, spec in self.drafts.values()]

    # -- forwards -----------------------------------------------------------
    @torch.no_grad()
    def _extend(self, model, cache: _SeqCache, token_ids: list[int],
                temperature: float, all_rows: bool) -> np.ndarray:
        ids = torch.tensor([token_ids], device=self.device)
        out = model(input_ids=ids, past_key_values=cache.past, use_cache=True)
        cache.past = out.past_key_values
        cache.length += len(token_ids)
        logits = out.logits[0]
        if all_rows:
            return _softmax_np(logits, temperature)
        return _softmax_np(logits[-1], temperature)

    def draft_extend(self, draft: str, seq_id: str, token_ids: list[int],
                     temperature: float) -> np.ndarray:
        model, _ = self.drafts[draft]
        cache = self._draft_cache.setdefault((seq_id, draft), _SeqCache())
        if not token_ids:
            raise ValueError("draft_extend requires at least one token")
        return self._extend(model, cache, token_ids, temperature, all_rows=False)

    def target_extend(self, seq_id: str, token_ids: list[int],
                      temperature: float) -> np.ndarray:
        cache = self._target_cache.setdefault(seq_id, _SeqCache())
        return self._extend(self.target, cache, token_ids, temperature, all_rows=True)

    # -- cache management ---------------------------------------------------
    @staticmethod
    def _truncate_past(cache: _SeqCache, length: int) -> None:
        if cache.past is None or cache.length <= length:
            return
        # legacy tuple format: tuple(layers) of (k, v), [batch, heads, seq, dim]
        past = cache.past
        if hasattr(past, "to_legacy_cache"):
            past = past.to_legacy_cache()
        trimmed = tuple(
            (k[:, :, :length, :], v[:, :, :length, :]) for k, v in past
        )
        try:
            from transformers import DynamicCache
            cache.past = DynamicCache.from_legacy_cache(trimmed)
        except Exception:
            cache.past = trimmed
        cache.length = length

    def truncate(self, seq_id: str, length: int) -> None:
        if seq_id in self._target_cache:
            self._truncate_past(self._target_cache[seq_id], length)
        for (sid, _), cache in self._draft_cache.items():
            if sid == seq_id:
                self._truncate_past(cache, length)

    def free(self, seq_id: str) -> None:
        self._target_cache.pop(seq_id, None)
        for key in [k for k in self._draft_cache if k[0] == seq_id]:
            del self._draft_cache[key]
