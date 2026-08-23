"""Continuous-batching speculative-decoding engine.

Each engine iteration ("step") advances every running sequence by one
speculation round, in three phases:

  A. draft phase   — each sequence's chosen draft proposes candidates: a
                     γ-token chain, or a branching token tree (`mode="tree"`);
  B. verify phase  — the target scores all of it. Chain and target-only
                     sequences share ONE batched call (`target_extend_batch`
                     when the backend provides it); tree sequences resolve
                     their candidate paths through `target_tree_dists`;
  C. commit phase  — rejection sampling per sequence, KV rollback to the
                     accepted prefix, token emission, and feedback into
                     telemetry, the bandit, the γ controller, and the draft
                     health monitor.

Sequences join and leave the batch between steps (continuous batching), so a
long generation never blocks a short one behind it. The draft is resolved per
request — "auto" (bandit), an explicit pool name, or "off" for a target-only
baseline — which is what makes drafts swappable at request time.

Admission is priority-ordered and KV-budget-aware: when the block pool cannot
cover a new sequence's worst-case step, a running sequence is preempted back
to the queue rather than the allocator being allowed to fail mid-step.

KV bookkeeping invariant: `seq.tokens` is the committed sequence;
`target_cache_len` / `draft_cache_len[name]` track how much of it each model's
cache holds. Chain speculation writes speculative tokens into the target cache
and rolls back the rejected tail with `backend.truncate`; tree speculation
scores candidate paths without committing them, so it needs no rollback. Both
leave every cache holding exactly a prefix of `seq.tokens` between steps.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import heapq
import itertools
import logging
import time

import numpy as np

from specd.adaptive import AdaptiveGamma
from specd.backends.base import DraftSpec, ModelBackend
from specd.config import EngineConfig
from specd.core.kv import KVBudget
from specd.core.request import GenParams, SeqStatus, Sequence, SpecMode, StepRecord
from specd.core.spec_decode import sample, verify
from specd.core.tree import ROOT, SpecTree, verify_tree
from specd.domains import classify
from specd.health import HealthMonitor
from specd.scheduler import DraftScheduler
from specd.telemetry import Telemetry

log = logging.getLogger("specd.engine")


class QueueFull(RuntimeError):
    """Raised when the waiting queue is at capacity (load shedding)."""


class Engine:
    def __init__(
        self,
        backend: ModelBackend,
        config: EngineConfig | None = None,
        scheduler: DraftScheduler | None = None,
        telemetry: Telemetry | None = None,
        adaptive: AdaptiveGamma | None = None,
        health: HealthMonitor | None = None,
        kv: KVBudget | None = None,
    ):
        self.backend = backend
        self.config = config or EngineConfig()
        cfg = self.config
        self.scheduler = scheduler or DraftScheduler(
            exploration=cfg.ucb_exploration,
            min_samples=cfg.min_samples_before_exploit,
        )
        self.telemetry = telemetry or Telemetry(ema_alpha=cfg.ema_alpha)
        self.adaptive = adaptive or AdaptiveGamma(
            gamma_max=cfg.max_gamma, default_gamma=cfg.default_gamma,
            min_samples=cfg.adaptive_min_samples, enabled=cfg.adaptive_gamma,
        )
        self.health = health or HealthMonitor(
            acceptance_floor=cfg.acceptance_floor,
            cooldown_s=cfg.breaker_cooldown_s,
        )
        self.health_enabled = cfg.health_enabled
        self.kv = kv or KVBudget(
            total_blocks=cfg.kv_total_blocks, block_size=cfg.kv_block_size,
            enabled=cfg.kv_enabled,
        )

        # priority queue of waiting sequences: (-priority, arrival, seq)
        self._waiting: list[tuple[int, int, Sequence]] = []
        self._tiebreak = itertools.count()
        self._active: dict[str, Sequence] = {}
        self._all: dict[str, Sequence] = {}
        self._task: asyncio.Task | None = None
        self._running = False
        self._wake = asyncio.Event()
        self.steps_executed = 0
        self.rejected_requests = 0
        self.expired_requests = 0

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

    # -- draft resolution ---------------------------------------------------
    def _healthy_names(self) -> set[str]:
        names = [d.name for d in self.backend.list_drafts()]
        if not self.health_enabled:
            return set(names)
        return set(self.health.filter_pool(names))

    def _modes(self) -> tuple[str, ...]:
        """Speculation shapes the scheduler may choose between."""
        if self.backend.supports_tree:
            return (SpecMode.CHAIN.value, SpecMode.TREE.value)
        return (SpecMode.CHAIN.value,)

    def _resolve_plan(self, seq: Sequence, requested: str) -> list[dict]:
        """Pick the draft — and, when asked, the speculation shape.

        The scheduler's arm is a (draft, mode) plan, so `"draft": "auto"` with
        `"mode": "auto"` lets it learn both jointly: which draft suits this
        domain, and whether branching is worth its extra draft forwards there.
        """
        events: list[dict] = []
        pool = self.backend.list_drafts()
        if not pool and requested != "off":
            raise ValueError("draft pool is empty")
        healthy = self._healthy_names()
        auto_mode = seq.mode == SpecMode.AUTO.value

        if requested == "off":
            seq.draft_name = None
            seq.mode = SpecMode.OFF.value
            return events

        if requested != "auto":
            if requested not in {d.name for d in pool}:
                raise KeyError(f"unknown draft {requested!r}")
            if requested in healthy:
                seq.draft_name = requested
                if auto_mode:
                    _, mode, explanation = self.scheduler.choose_plan(
                        seq.domain, pool, modes=self._modes(), draft=requested)
                    seq.mode = mode
                    events.append({"type": "scheduled", **explanation})
                return events
            # explicitly requested draft is circuit-broken: fail over rather
            # than knowingly serving the request at collapsed throughput
            name, mode, _ = self.scheduler.choose_plan(
                seq.domain, pool, modes=self._modes() if auto_mode else (seq.mode,),
                allowed=healthy)
            seq.draft_name = name
            seq.mode = mode
            events.append({"type": "draft_fallback", "requested": requested,
                           "using": name, "reason": "circuit_breaker_open"})
            return events

        modes = self._modes() if auto_mode else (seq.mode,)
        name, mode, explanation = self.scheduler.choose_plan(
            seq.domain, pool, modes=modes, allowed=healthy)
        seq.draft_name = name
        seq.mode = mode
        events.append({"type": "scheduled", **explanation})
        return events

    # -- submission ---------------------------------------------------------
    async def submit(self, params: GenParams) -> Sequence:
        seq = Sequence(params=params)
        seq.domain = classify(params.prompt)
        seq.prompt_tokens = self.backend.tokenize(params.prompt)
        seq.tokens = list(seq.prompt_tokens)
        seq.mode = params.mode

        if len(seq.prompt_tokens) > self.config.max_prompt_tokens:
            raise ValueError(
                f"prompt has {len(seq.prompt_tokens)} tokens, "
                f"limit is {self.config.max_prompt_tokens}"
            )
        if len(self._waiting) >= self.config.max_waiting:
            self.rejected_requests += 1
            raise QueueFull(
                f"{len(self._waiting)} requests already queued "
                f"(limit {self.config.max_waiting})"
            )

        if params.mode == SpecMode.TREE.value and not self.backend.supports_tree:
            raise ValueError("backend does not support tree speculation")
        events = self._resolve_plan(seq, params.draft)
        if seq.draft_name is None:
            seq.mode = SpecMode.OFF.value

        self._all[seq.request_id] = seq
        for event in events:
            seq.events.put_nowait(event)
        heapq.heappush(
            self._waiting, (-params.priority, next(self._tiebreak), seq)
        )
        self._wake.set()
        self.telemetry.record_request(
            "request_start",
            {"request_id": seq.request_id, "domain": seq.domain,
             "draft": seq.draft_name or "off", "mode": seq.mode,
             "priority": params.priority},
        )
        return seq

    def get(self, request_id: str) -> Sequence | None:
        return self._all.get(request_id)

    def cancel(self, request_id: str) -> bool:
        seq = self._all.get(request_id)
        if seq is None or seq.status in (
            SeqStatus.FINISHED, SeqStatus.CANCELLED, SeqStatus.EXPIRED,
            SeqStatus.ERROR, SeqStatus.REJECTED,
        ):
            return False
        seq.status = SeqStatus.CANCELLED
        self._wake.set()
        return True

    # -- main loop ----------------------------------------------------------
    async def _loop(self) -> None:
        while self._running:
            self._admit()
            if not self._active:
                self._wake.clear()
                if self._waiting:
                    # queued work we could not admit (KV pressure): retry soon
                    await asyncio.sleep(0.002)
                    continue
                await self._wake.wait()
                continue
            try:
                self._step_all()
                self._enforce_budget()
            except Exception:
                log.exception("engine step failed")
            await asyncio.sleep(self.config.step_yield_s)

    def _admit(self) -> None:
        attempts = 0
        while self._waiting and len(self._active) < self.config.max_batch_size:
            attempts += 1
            if attempts > self.config.max_batch_size * 4:
                break  # capacity is genuinely gone; try again next iteration
            _, _, seq = self._waiting[0]

            if seq.status is SeqStatus.CANCELLED:
                heapq.heappop(self._waiting)
                self._finish(seq, SeqStatus.CANCELLED)
                continue
            if seq.expired:
                heapq.heappop(self._waiting)
                self.expired_requests += 1
                self._finish(seq, SeqStatus.EXPIRED)
                continue

            gamma = self._gamma_for(seq)
            reserve = len(seq.tokens) + gamma + 1
            caches = 1 if seq.draft_name is None else 2
            if not self.kv.can_admit(reserve, caches):
                if not self._make_room(reserve, caches, seq):
                    break
            heapq.heappop(self._waiting)
            self.kv.admit(seq.request_id, seq.tokens,
                          priority=seq.params.priority, caches=caches)
            seq.status = SeqStatus.RUNNING
            if seq.started_at is None:
                seq.started_at = time.monotonic()
            self.backend.note_sequence(seq.request_id, {"domain": seq.domain})
            self._active[seq.request_id] = seq

    def _make_room(self, reserve: int, caches: int, incoming: Sequence) -> bool:
        """Preempt running sequences until `incoming` fits. False if it can't."""
        guard = 0
        while not self.kv.can_admit(reserve, caches):
            guard += 1
            if guard > self.config.max_batch_size + 1:
                return False
            victim_id = self.kv.pick_victim()
            if victim_id is None:
                return False
            victim = self._active.get(victim_id)
            if victim is None:
                self.kv.release(victim_id)
                continue
            # never preempt on behalf of a strictly lower-priority arrival
            if victim.params.priority > incoming.params.priority:
                return False
            self._preempt(victim)
        return True

    def _enforce_budget(self) -> None:
        """Evict until live sequences fit the block pool again.

        Admission reserves for one step, but sequences also *grow* as they
        generate, so the pool can go over budget between admissions. Checking
        only at admission is how a serving layer ends up failing an allocation
        mid-step. The last running sequence is never evicted — forward progress
        matters more than a strictly observed watermark, and evicting the only
        runner would livelock the engine.
        """
        if not self.kv.enabled:
            return
        guard = 0
        while self.kv.used_blocks > self.kv.total_blocks and len(self._active) > 1:
            guard += 1
            if guard > self.config.max_batch_size + 1:
                break
            victim_id = self.kv.pick_victim()
            if victim_id is None:
                break
            victim = self._active.get(victim_id)
            if victim is None:
                self.kv.release(victim_id)
                continue
            self._preempt(victim)

    def _preempt(self, seq: Sequence) -> None:
        """Evict a running sequence back to the queue, freeing its caches.

        Committed tokens survive; the caches do not, so resuming costs one
        re-prefill. This is recompute-based preemption: strictly bounded
        memory in exchange for repeated prefill work.
        """
        self._active.pop(seq.request_id, None)
        self.kv.preempt(seq.request_id)
        self.backend.free(seq.request_id)
        seq.reset_caches()
        seq.preemptions += 1
        seq.status = SeqStatus.PREEMPTED
        seq.events.put_nowait({
            "type": "preempted", "request_id": seq.request_id,
            "generated_tokens": seq.num_generated,
        })
        self.telemetry.record_request(
            "request_preempted",
            {"request_id": seq.request_id, "generated_tokens": seq.num_generated},
        )
        heapq.heappush(
            self._waiting, (-seq.params.priority, next(self._tiebreak), seq)
        )

    def _gamma_for(self, seq: Sequence) -> int:
        if seq.draft_name is None:
            return 0
        if seq.params.gamma is not None:
            return min(seq.params.gamma, self.config.max_gamma)
        spec = self._spec(seq.draft_name)
        cost = spec.cost if spec else 0.15
        return min(
            self.adaptive.gamma_for(seq.draft_name, seq.domain, cost),
            self.config.max_gamma,
        )

    def _spec(self, name: str) -> DraftSpec | None:
        for d in self.backend.list_drafts():
            if d.name == name:
                return d
        return None

    # -- one engine step ----------------------------------------------------
    def _step_all(self) -> None:
        for seq in list(self._active.values()):
            if seq.status is SeqStatus.CANCELLED:
                self._finish(seq, SeqStatus.CANCELLED)
            elif seq.expired:
                self.expired_requests += 1
                self._finish(seq, SeqStatus.EXPIRED)

        seqs = [s for s in self._active.values() if s.status is SeqStatus.RUNNING]
        if not seqs:
            return
        self.steps_executed += 1

        flat_plans, tree_plans = [], []
        for seq in seqs:
            try:
                plan = self._draft_phase(seq)
            except Exception as exc:
                log.exception("draft phase failed for %s", seq.request_id)
                if seq.draft_name:
                    self.health.record_error(seq.draft_name)
                self._fail(seq, exc)
                continue
            (tree_plans if plan["kind"] == "tree" else flat_plans).append(plan)

        # Phase B: one batched target pass for every chain/target-only sequence
        if flat_plans:
            batch = [(p["seq"].request_id, p["target_input"]) for p in flat_plans]
            temps = [p["seq"].params.temperature for p in flat_plans]
            extend_batch = getattr(self.backend, "target_extend_batch", None)
            try:
                if extend_batch is not None:
                    all_rows = extend_batch(batch, temps)
                else:
                    all_rows = [
                        self.backend.target_extend(sid, toks, t)
                        for (sid, toks), t in zip(batch, temps)
                    ]
            except Exception as exc:
                log.exception("batched verification failed")
                for plan in flat_plans:
                    self._fail(plan["seq"], exc)
                all_rows, flat_plans = [], []
            for plan, rows in zip(flat_plans, all_rows):
                try:
                    self._commit_chain(plan, rows)
                except Exception as exc:
                    log.exception("commit failed for %s", plan["seq"].request_id)
                    self._fail(plan["seq"], exc)

        for plan in tree_plans:
            try:
                self._verify_and_commit_tree(plan)
            except Exception as exc:
                log.exception("tree step failed for %s", plan["seq"].request_id)
                if plan["seq"].draft_name:
                    self.health.record_error(plan["seq"].draft_name)
                self._fail(plan["seq"], exc)

    # -- phase A ------------------------------------------------------------
    def _rng(self, seq: Sequence) -> np.random.Generator:
        if not hasattr(seq, "_rng"):
            seed = seq.params.seed
            if seed is None:
                # derived from the request id rather than hash(), whose string
                # seeding is randomized per process
                digest = hashlib.blake2b(seq.request_id.encode(), digest_size=4)
                seed = int.from_bytes(digest.digest(), "big")
            seq._rng = np.random.default_rng(seed)
        return seq._rng

    def _draft_phase(self, seq: Sequence) -> dict:
        target_delta = seq.tokens[seq.target_cache_len:]
        if seq.draft_name is None:
            return {"kind": "flat", "seq": seq, "gamma": 0, "proposed": [],
                    "q_dists": [], "target_input": target_delta,
                    "delta_len": len(target_delta)}
        if seq.mode == SpecMode.TREE.value:
            return self._draft_tree(seq, target_delta)
        return self._draft_chain(seq, target_delta)

    def _draft_chain(self, seq: Sequence, target_delta: list[int]) -> dict:
        rng, temp = self._rng(seq), seq.params.temperature
        gamma = self._gamma_for(seq)
        draft = seq.draft_name
        total = len(seq.tokens)
        draft_delta = seq.tokens[seq.draft_cache_len.get(draft, 0):]
        dist = self.backend.draft_extend(draft, seq.request_id, draft_delta, temp)
        proposed, q_dists = [], []
        for i in range(gamma):
            x = sample(dist, rng)
            proposed.append(x)
            q_dists.append(dist)
            if i < gamma - 1:
                dist = self.backend.draft_extend(draft, seq.request_id, [x], temp)
        seq.draft_cache_len[draft] = total + max(gamma - 1, 0)
        return {"kind": "flat", "seq": seq, "gamma": gamma, "proposed": proposed,
                "q_dists": q_dists, "target_input": target_delta + proposed,
                "delta_len": len(target_delta)}

    def _draft_tree(self, seq: Sequence, target_delta: list[int]) -> dict:
        """Build a candidate tree; one draft forward per node that gets children."""
        rng, temp = self._rng(seq), seq.params.temperature
        draft = seq.draft_name
        widths = tuple(seq.params.tree_widths or self.config.tree_widths)
        max_nodes = self.config.max_tree_nodes

        draft_delta = seq.tokens[seq.draft_cache_len.get(draft, 0):]
        if draft_delta:
            q_root = self.backend.draft_extend(draft, seq.request_id, draft_delta, temp)
        else:
            q_root = self.backend.draft_dist_at(draft, seq.request_id, [], temp)
        seq.draft_cache_len[draft] = len(seq.tokens)

        tree = SpecTree()
        frontier = [(ROOT, q_root)]
        draft_forwards = 1
        for depth, width in enumerate(widths):
            new_nodes = []
            for parent, q in frontier:
                for _ in range(width):
                    if tree.size >= max_nodes:
                        break
                    new_nodes.append(tree.add(sample(q, rng), parent, q))
            if not new_nodes or depth == len(widths) - 1 or tree.size >= max_nodes:
                break
            frontier = []
            for node in new_nodes:
                q_child = self.backend.draft_dist_at(
                    draft, seq.request_id, tree.path_to(node), temp)
                draft_forwards += 1
                frontier.append((node, q_child))

        # every node is scored: internal nodes to test their children, leaves
        # to supply the bonus token when a full path is accepted
        scored = list(range(tree.size))
        paths = [[]] + [tree.path_to(n) for n in scored]
        return {"kind": "tree", "seq": seq, "tree": tree, "paths": paths,
                "scored": scored, "target_input": target_delta,
                "draft_forwards": draft_forwards,
                "depth": max((n.depth for n in tree.nodes), default=0)}

    # -- phase C ------------------------------------------------------------
    def _commit_chain(self, plan: dict, rows: np.ndarray) -> None:
        seq: Sequence = plan["seq"]
        rng = self._rng(seq)
        gamma, proposed = plan["gamma"], plan["proposed"]
        delta_len = plan["delta_len"]
        total = len(seq.tokens)
        seq.target_cache_len = total + gamma

        if gamma == 0:
            committed, accepted = [sample(rows[-1], rng)], 0
            cost_units = 1.0
        else:
            p_dists = [rows[delta_len - 1 + i] for i in range(gamma + 1)]
            result = verify(proposed, plan["q_dists"], p_dists, rng)
            committed = proposed[: result.num_accepted] + [result.extra_token]
            accepted = result.num_accepted
            spec = self._spec(seq.draft_name)
            cost_units = 1.0 + gamma * (spec.cost if spec else 0.15)

        seq.tokens.extend(committed)
        keep = total + accepted
        self.backend.truncate(seq.request_id, keep)
        seq.target_cache_len = min(seq.target_cache_len, keep)
        if seq.draft_name is not None:
            seq.draft_cache_len[seq.draft_name] = min(
                seq.draft_cache_len.get(seq.draft_name, 0), keep)
        self._record_step(seq, proposed=gamma, accepted=accepted,
                          cost_units=cost_units, nodes=0, verified=gamma + 1)
        self._emit(seq, committed, accepted, gamma)

    def _verify_and_commit_tree(self, plan: dict) -> None:
        seq: Sequence = plan["seq"]
        rng, temp = self._rng(seq), seq.params.temperature
        tree: SpecTree = plan["tree"]
        total = len(seq.tokens)

        _, dists = self.backend.target_tree_dists(
            seq.request_id, plan["target_input"], plan["paths"], temp)
        # candidate paths are scored without being committed, so the target
        # cache now holds exactly the committed prefix — no rollback needed
        seq.target_cache_len = total

        p_at = {ROOT: dists[0]}
        for node, dist in zip(plan["scored"], dists[1:]):
            p_at[node] = dist
        result = verify_tree(tree, p_at, rng)
        committed = list(result.accepted_path) + [result.extra_token]
        accepted = len(result.accepted_path)

        spec = self._spec(seq.draft_name)
        cost = spec.cost if spec else 0.15
        cost_units = (
            1.0
            + plan["draft_forwards"] * cost
            + max(len(plan["paths"]) - 1, 0) * self.config.tree_position_cost
        )
        seq.tokens.extend(committed)
        self._record_step(seq, proposed=plan["depth"], accepted=accepted,
                          cost_units=cost_units, nodes=tree.size,
                          verified=len(plan["paths"]))
        self._emit(seq, committed, accepted, plan["depth"])

    def _record_step(self, seq: Sequence, *, proposed: int, accepted: int,
                     cost_units: float, nodes: int, verified: int) -> None:
        seq.steps.append(StepRecord(proposed, accepted, time.monotonic(),
                                    cost_units=cost_units, nodes=nodes,
                                    verified=verified))
        self.kv.grow(seq.request_id, len(seq.tokens))
        if seq.draft_name is None or proposed <= 0:
            return
        self.telemetry.record_step(
            request_id=seq.request_id, draft=seq.draft_name, domain=seq.domain,
            proposed=proposed, accepted=accepted, mode=seq.mode,
            nodes=nodes, cost_units=round(cost_units, 4),
        )
        spec = self._spec(seq.draft_name)
        if spec is not None:
            self.scheduler.observe(seq.domain, spec, accepted, proposed, proposed,
                                   cost_units=cost_units, mode=seq.mode)
        self.adaptive.observe(seq.draft_name, seq.domain, proposed, accepted)
        if self.health_enabled:
            self.health.record_step(seq.draft_name, proposed, accepted)

    def _emit(self, seq: Sequence, committed: list[int], accepted: int,
              proposed: int) -> None:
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
                "accepted_in_step": accepted, "proposed_in_step": proposed,
            })
            if tok == self.backend.eos_token_id:
                finished = True
                break
        # drop committed-but-unemitted overshoot (past eos or the token budget)
        del seq.tokens[len(seq.prompt_tokens) + prev_generated + emitted:]
        if seq.num_generated >= seq.params.max_new_tokens:
            finished = True
        if finished:
            self._finish(seq, SeqStatus.FINISHED)

    # -- teardown -----------------------------------------------------------
    def _fail(self, seq: Sequence, exc: Exception) -> None:
        seq.error = f"{type(exc).__name__}: {exc}"
        self._finish(seq, SeqStatus.ERROR)

    def _finish(self, seq: Sequence, status: SeqStatus) -> None:
        seq.status = status
        seq.finished_at = time.monotonic()
        self._active.pop(seq.request_id, None)
        self.kv.release(seq.request_id)
        self.backend.free(seq.request_id)
        stats = seq.stats()
        seq.events.put_nowait({"type": "done", "status": status.value, "stats": stats})
        self.telemetry.record_request("request_end", {"status": status.value, **stats})

    # -- introspection ------------------------------------------------------
    def stats(self) -> dict:
        return {
            "running": len(self._active),
            "waiting": len(self._waiting),
            "steps_executed": self.steps_executed,
            "rejected_requests": self.rejected_requests,
            "expired_requests": self.expired_requests,
            "preemptions": self.kv.preemptions,
        }
