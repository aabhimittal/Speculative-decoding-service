"""Continuous-batching speculative-decoding engine.

Each engine iteration ("step") advances every running sequence by one
speculative round, in three phases:

  A. draft phase   — each sequence's chosen draft autoregressively proposes
                     γ tokens (γ draft forwards, cheap);
  B. verify phase  — all sequences' pending+proposed tokens go to the target
                     in ONE batched call (`target_extend_batch` when the
                     backend provides it), amortizing the expensive model;
  C. commit phase  — rejection sampling per sequence, KV rollback to the
                     accepted prefix, token emission, telemetry + bandit
                     feedback.

Sequences join and leave the batch between steps (continuous batching), so a
long generation never blocks a short one behind it. The draft is resolved
per request — "auto" (bandit), an explicit pool name, or "off" for a
target-only baseline — which is what makes drafts swappable at request time.

KV bookkeeping invariant: `seq.tokens` is the committed sequence;
`target_cache_len` / `draft_cache_len[name]` track how much of it each
model's cache has processed. Rejected speculative tokens are rolled back with
`backend.truncate` at the end of every step, so caches only ever hold a
prefix of the committed sequence between steps.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

import numpy as np

from specd.backends.base import DraftSpec, ModelBackend
from specd.config import EngineConfig
from specd.core.request import GenParams, SeqStatus, Sequence, StepRecord
from specd.core.spec_decode import sample, verify
from specd.domains import classify
from specd.scheduler import DraftScheduler
from specd.telemetry import Telemetry

log = logging.getLogger("specd.engine")


class Engine:
    def __init__(
        self,
        backend: ModelBackend,
        config: EngineConfig | None = None,
        scheduler: DraftScheduler | None = None,
        telemetry: Telemetry | None = None,
    ):
        self.backend = backend
        self.config = config or EngineConfig()
        self.scheduler = scheduler or DraftScheduler(
            exploration=self.config.ucb_exploration,
            min_samples=self.config.min_samples_before_exploit,
        )
        self.telemetry = telemetry or Telemetry(ema_alpha=self.config.ema_alpha)
        self._waiting: asyncio.Queue[Sequence] = asyncio.Queue(
            maxsize=self.config.max_waiting
        )
        self._active: dict[str, Sequence] = {}
        self._all: dict[str, Sequence] = {}
        self._task: asyncio.Task | None = None
        self._running = False
        self._wake = asyncio.Event()

    # -- lifecycle ----------------------------------------------------------
    async def start(self) -> None:
        if self._task is None:
            self._running = True
            self._task = asyncio.create_task(self._loop(), name="specd-engine")

    async def stop(self) -> None:
        self._running = False
        self._wake.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    # -- submission ---------------------------------------------------------
    async def submit(self, params: GenParams) -> Sequence:
        seq = Sequence(params=params)
        seq.domain = classify(params.prompt)
        seq.prompt_tokens = self.backend.tokenize(params.prompt)
        seq.tokens = list(seq.prompt_tokens)
        if len(seq.prompt_tokens) > self.config.max_prompt_tokens:
            raise ValueError("prompt too long")

        draft_req = params.draft
        pool = self.backend.list_drafts()
        if draft_req == "off":
            seq.draft_name = None
        elif draft_req == "auto":
            name, explanation = self.scheduler.choose(seq.domain, pool)
            seq.draft_name = name
            await seq.events.put({"type": "scheduled", **explanation})
        else:
            if draft_req not in {d.name for d in pool}:
                raise KeyError(f"unknown draft {draft_req!r}")
            seq.draft_name = draft_req

        self._all[seq.request_id] = seq
        await self._waiting.put(seq)
        self._wake.set()
        self.telemetry.record_request(
            "request_start",
            {"request_id": seq.request_id, "domain": seq.domain,
             "draft": seq.draft_name or "off"},
        )
        return seq

    def get(self, request_id: str) -> Sequence | None:
        return self._all.get(request_id)

    def cancel(self, request_id: str) -> bool:
        seq = self._all.get(request_id)
        if seq is None or seq.status in (SeqStatus.FINISHED, SeqStatus.CANCELLED):
            return False
        seq.status = SeqStatus.CANCELLED
        return True

    # -- main loop ----------------------------------------------------------
    async def _loop(self) -> None:
        while self._running:
            self._admit()
            if not self._active:
                self._wake.clear()
                await self._wake.wait()
                continue
            try:
                self._step_all()
            except Exception:
                log.exception("engine step failed")
            # cooperative yield so API handlers run between steps
            await asyncio.sleep(self.config.step_yield_s)

    def _admit(self) -> None:
        while (
            len(self._active) < self.config.max_batch_size
            and not self._waiting.empty()
        ):
            seq = self._waiting.get_nowait()
            if seq.status is SeqStatus.CANCELLED:
                self._finish(seq, SeqStatus.CANCELLED)
                continue
            seq.status = SeqStatus.RUNNING
            seq.started_at = time.monotonic()
            self.backend.note_sequence(seq.request_id, {"domain": seq.domain})
            self._active[seq.request_id] = seq

    def _step_all(self) -> None:
        seqs = [s for s in self._active.values() if s.status is SeqStatus.RUNNING]
        for seq in list(self._active.values()):
            if seq.status is SeqStatus.CANCELLED:
                self._finish(seq, SeqStatus.CANCELLED)
        if not seqs:
            return

        # Phase A: draft proposals per sequence
        plans = []
        for seq in seqs:
            try:
                plans.append(self._draft_phase(seq))
            except Exception:
                log.exception("draft phase failed for %s", seq.request_id)
                self._finish(seq, SeqStatus.ERROR)

        # Phase B: batched target verification
        batch = [(p["seq"].request_id, p["target_input"]) for p in plans]
        temps = [p["seq"].params.temperature for p in plans]
        extend_batch = getattr(self.backend, "target_extend_batch", None)
        if extend_batch is not None:
            all_rows = extend_batch(batch, temps)
        else:
            all_rows = [
                self.backend.target_extend(sid, toks, t)
                for (sid, toks), t in zip(batch, temps)
            ]

        # Phase C: rejection sampling, commit, emit
        for plan, rows in zip(plans, all_rows):
            try:
                self._commit_phase(plan, rows)
            except Exception:
                log.exception("commit failed for %s", plan["seq"].request_id)
                self._finish(plan["seq"], SeqStatus.ERROR)

    # -- per-sequence phases ------------------------------------------------
    def _rng(self, seq: Sequence) -> np.random.Generator:
        if not hasattr(seq, "_rng"):
            seed = seq.params.seed
            if seed is None:
                seed = abs(hash(seq.request_id)) % (2**32)
            seq._rng = np.random.default_rng(seed)
        return seq._rng

    def _draft_phase(self, seq: Sequence) -> dict:
        rng = self._rng(seq)
        temp = seq.params.temperature
        gamma = min(
            seq.params.gamma or self.config.default_gamma, self.config.max_gamma
        )
        total = len(seq.tokens)
        target_delta = seq.tokens[seq.target_cache_len:]

        if seq.draft_name is None:
            # target-only baseline: no proposal, verify pass just extends
            return {
                "seq": seq, "gamma": 0, "proposed": [], "q_dists": [],
                "target_input": target_delta, "delta_len": len(target_delta),
            }

        draft = seq.draft_name
        draft_delta = seq.tokens[seq.draft_cache_len.get(draft, 0):]
        dist = self.backend.draft_extend(draft, seq.request_id, draft_delta, temp)
        proposed: list[int] = []
        q_dists: list[np.ndarray] = []
        for i in range(gamma):
            x = sample(dist, rng)
            proposed.append(x)
            q_dists.append(dist)
            if i < gamma - 1:
                dist = self.backend.draft_extend(draft, seq.request_id, [x], temp)
        # draft cache now holds tokens + proposed[:-1]
        seq.draft_cache_len[draft] = total + gamma - 1
        return {
            "seq": seq, "gamma": gamma, "proposed": proposed, "q_dists": q_dists,
            "target_input": target_delta + proposed,
            "delta_len": len(target_delta),
        }

    def _commit_phase(self, plan: dict, rows: np.ndarray) -> None:
        seq: Sequence = plan["seq"]
        rng = self._rng(seq)
        gamma, proposed = plan["gamma"], plan["proposed"]
        delta_len = plan["delta_len"]
        total = len(seq.tokens)
        seq.target_cache_len = total + gamma

        if gamma == 0:
            # target-only: sample one token from the last row
            committed = [sample(rows[-1], rng)]
            accepted = 0
        else:
            # rows[delta_len-1 : delta_len+gamma] are the γ+1 verification dists
            p_dists = [rows[delta_len - 1 + i] for i in range(gamma + 1)]
            result = verify(proposed, plan["q_dists"], p_dists, rng)
            committed = proposed[: result.num_accepted] + [result.extra_token]
            accepted = result.num_accepted

        seq.tokens.extend(committed)
        keep = total + accepted  # valid cache prefix (extra token not yet fed)
        self.backend.truncate(seq.request_id, keep)
        seq.target_cache_len = min(seq.target_cache_len, keep)
        if seq.draft_name is not None:
            seq.draft_cache_len[seq.draft_name] = min(
                seq.draft_cache_len[seq.draft_name], keep
            )
        seq.steps.append(StepRecord(gamma, accepted, time.monotonic()))

        if seq.draft_name is not None:
            self.telemetry.record_step(
                request_id=seq.request_id, draft=seq.draft_name,
                domain=seq.domain, proposed=gamma, accepted=accepted,
            )
            spec = next(
                d for d in self.backend.list_drafts() if d.name == seq.draft_name
            )
            self.scheduler.observe(seq.domain, spec, accepted, gamma, gamma)

        # emit committed tokens, honoring eos and max_new_tokens
        finished = False
        prev_generated = seq.num_generated - len(committed)
        budget = seq.params.max_new_tokens - prev_generated
        emitted = 0
        for i, tok in enumerate(committed):
            if i >= budget:
                finished = True
                break
            emitted += 1
            seq.events.put_nowait({
                "type": "token", "token_id": int(tok),
                "text": self.backend.detokenize([int(tok)]),
                "accepted_in_step": accepted, "proposed_in_step": gamma,
            })
            if tok == self.backend.eos_token_id:
                finished = True
                break
        # drop committed-but-unemitted overshoot (past eos or token budget)
        del seq.tokens[len(seq.prompt_tokens) + prev_generated + emitted:]
        if seq.num_generated >= seq.params.max_new_tokens:
            finished = True
        if finished:
            self._finish(seq, SeqStatus.FINISHED)

    def _finish(self, seq: Sequence, status: SeqStatus) -> None:
        seq.status = status
        seq.finished_at = time.monotonic()
        self._active.pop(seq.request_id, None)
        self.backend.free(seq.request_id)
        stats = seq.stats()
        seq.events.put_nowait({"type": "done", "status": status.value, "stats": stats})
        self.telemetry.record_request(
            "request_end", {"status": status.value, **stats}
        )
