"""Industrial edge cases.

Two things must hold no matter what the traffic does. Correctness: committed
tokens always come from the target's distribution, whatever draft, γ, or
speculation mode produced them. Liveness: every admitted request reaches a
terminal state, and one bad request never takes the batch down with it.
"""

import asyncio

import numpy as np
import pytest

from specd.backends.mock import MockBackend, MockDraft
from specd.backends.base import DraftSpec
from specd.config import EngineConfig
from specd.core.engine import Engine, QueueFull
from specd.core.request import GenParams, SeqStatus
from specd.core.spec_decode import sample, verify
from specd.domains import classify

TERMINAL = {SeqStatus.FINISHED, SeqStatus.CANCELLED, SeqStatus.EXPIRED,
            SeqStatus.ERROR, SeqStatus.REJECTED}


async def _drain(seq, timeout=30):
    tokens = []
    while True:
        ev = await asyncio.wait_for(seq.events.get(), timeout=timeout)
        if ev["type"] == "token":
            tokens.append(ev["token_id"])
        elif ev["type"] == "done":
            return tokens, ev


@pytest.fixture
async def engine():
    eng = Engine(MockBackend(), EngineConfig())
    await eng.start()
    yield eng
    await eng.stop()


# ---------------------------------------------------------------- inputs ---
@pytest.mark.parametrize("prompt", ["", "   ", "\n\t ", "a", "?" * 500])
async def test_degenerate_prompts_still_generate(engine, prompt):
    seq = await engine.submit(GenParams(
        prompt=prompt, max_new_tokens=4, draft="draft-tiny-68m", seed=1))
    tokens, done = await _drain(seq)
    assert done["status"] == "finished"
    assert seq.prompt_tokens, "tokenizer must never produce an empty sequence"


async def test_unicode_prompt_routes_to_multilingual_and_survives(engine):
    prompt = "こんにちは、世界。これはテストです 🌏 привет"
    assert classify(prompt) == "multilingual"
    seq = await engine.submit(GenParams(
        prompt=prompt, max_new_tokens=8, draft="auto", seed=2))
    _, done = await _drain(seq)
    assert done["status"] == "finished"
    assert done["stats"]["domain"] == "multilingual"


async def test_oversized_prompt_is_rejected_not_truncated(engine):
    engine.config.max_prompt_tokens = 16
    with pytest.raises(ValueError, match="limit is 16"):
        await engine.submit(GenParams(prompt=" ".join(["word"] * 100)))


async def test_exactly_one_token_never_overshoots(engine):
    """γ commits several tokens at once; the budget must still be exact."""
    for gamma in (1, 4, 16):
        seq = await engine.submit(GenParams(
            prompt="one token only", max_new_tokens=1,
            draft="draft-general-2b", gamma=gamma, seed=gamma))
        tokens, done = await _drain(seq)
        assert len(tokens) == 1, f"gamma={gamma} emitted {len(tokens)}"
        assert done["stats"]["generated_tokens"] == 1
        assert seq.num_generated == 1


async def test_gamma_is_clamped_to_the_configured_maximum(engine):
    engine.config.max_gamma = 4
    seq = await engine.submit(GenParams(
        prompt="clamp me", max_new_tokens=16,
        draft="draft-tiny-68m", gamma=999, seed=1))
    await _drain(seq)
    assert max(s.proposed for s in seq.steps) == 4


@pytest.mark.parametrize("temperature", [1e-3, 0.05, 1.0, 4.0])
async def test_extreme_temperatures_produce_no_nan(engine, temperature):
    seq = await engine.submit(GenParams(
        prompt="temperature sweep", max_new_tokens=12,
        draft="draft-general-2b", temperature=temperature, seed=3))
    tokens, done = await _drain(seq)
    assert done["status"] == "finished"
    assert all(isinstance(t, int) and t >= 0 for t in tokens)


def test_rejection_sampling_handles_degenerate_distributions():
    """p and q identical and one-hot: residual is all zeros, and the fallback
    must still return a valid token rather than dividing by zero."""
    rng = np.random.default_rng(0)
    one_hot = np.zeros(8)
    one_hot[3] = 1.0
    result = verify([3], [one_hot], [one_hot, one_hot], rng)
    assert result.num_accepted == 1
    assert 0 <= result.extra_token < 8

    # a token the draft assigns zero mass to can never be accepted
    q = np.array([0.5, 0.5, 0.0, 0.0])
    p = np.array([0.0, 0.0, 0.5, 0.5])
    r2 = verify([2], [q], [p, p], rng)
    assert r2.num_accepted == 0 and r2.extra_token in (2, 3)


# ----------------------------------------------------------- correctness ---
async def test_output_distribution_invariant_to_speculation_settings():
    """The core guarantee, measured end to end through the engine.

    Draft, γ, and tree-vs-chain change only *speed*. The first committed token
    must follow the same distribution in every configuration, including
    target-only decoding. Rather than asserting an arbitrary total-variation
    threshold, the cross-configuration distance is compared against the
    sampling noise floor measured between two independent target-only runs.
    """
    eng = Engine(MockBackend(), EngineConfig(max_batch_size=64, max_waiting=4096))
    await eng.start()
    trials = 1500

    # Seed ranges must be disjoint AND fixed: two configurations that share
    # seeds produce near-identical samples, which would collapse the measured
    # noise floor and make any real deviation look enormous by comparison.
    # (Deriving them from hash() also breaks under PYTHONHASHSEED randomization.)
    async def collect(base, **params):
        counts = np.zeros(eng.backend.vocab_size)
        for chunk in range(0, trials, 250):
            seqs = [await eng.submit(GenParams(
                prompt="distribution invariance probe", max_new_tokens=1,
                temperature=0.7, seed=base + chunk + i, **params))
                for i in range(250)]
            for tokens, _ in await asyncio.gather(*[_drain(s) for s in seqs]):
                counts[tokens[0]] += 1
        return counts / counts.sum()

    def tv(a, b):
        return 0.5 * float(np.abs(a - b).sum())

    try:
        ref_a = await collect(1_000_000, draft="off")
        ref_b = await collect(2_000_000, draft="off")
        chain = await collect(3_000_000, draft="draft-tiny-68m", gamma=6)
        tree = await collect(4_000_000, draft="draft-tiny-68m",
                             mode="tree", tree_widths=(3, 2))
    finally:
        await eng.stop()

    # Two independent target-only runs differ only by sampling noise; any
    # speculative configuration must sit within the same band.
    noise = tv(ref_a, ref_b)
    assert noise > 0.01, f"noise floor {noise:.4f} is implausibly low"
    for name, dist in (("chain", chain), ("tree", tree)):
        distance = tv(ref_a, dist)
        assert distance < noise * 1.75 + 0.02, (
            f"{name} deviates from target-only: TV={distance:.4f}, "
            f"noise floor={noise:.4f}"
        )


# --------------------------------------------------------- fault handling ---
class FaultyBackend(MockBackend):
    """Injects failures into a chosen phase for a chosen sequence."""

    def __init__(self, fail_on: str, victim_prefix: str = ""):
        super().__init__()
        self.fail_on = fail_on
        self.victim_prefix = victim_prefix
        self.calls = 0

    def _should_fail(self, seq_id: str) -> bool:
        return not self.victim_prefix or seq_id.endswith(self.victim_prefix)

    def draft_extend(self, draft, seq_id, token_ids, temperature):
        if self.fail_on == "draft" and self._should_fail(seq_id):
            raise RuntimeError("draft worker died")
        return super().draft_extend(draft, seq_id, token_ids, temperature)

    def target_extend(self, seq_id, token_ids, temperature):
        if self.fail_on == "target":
            self.calls += 1
            if self.calls > 2:
                raise RuntimeError("target OOM")
        return super().target_extend(seq_id, token_ids, temperature)


async def test_draft_failure_fails_only_that_request():
    eng = Engine(FaultyBackend("draft"), EngineConfig())
    await eng.start()
    try:
        bad = await eng.submit(GenParams(
            prompt="this one explodes", max_new_tokens=8, draft="draft-tiny-68m"))
        _, done = await _drain(bad)
        assert done["status"] == "error"
        assert "draft worker died" in done["stats"]["error"]
        # engine is still alive and serving
        ok = await eng.submit(GenParams(
            prompt="target only still works", max_new_tokens=4, draft="off"))
        _, done_ok = await _drain(ok)
        assert done_ok["status"] == "finished"
    finally:
        await eng.stop()


async def test_draft_failure_is_reported_to_the_health_monitor():
    eng = Engine(FaultyBackend("draft"), EngineConfig())
    await eng.start()
    try:
        for _ in range(4):
            seq = await eng.submit(GenParams(
                prompt="failing draft", max_new_tokens=4, draft="draft-tiny-68m"))
            await _drain(seq)
        assert not eng.health.available("draft-tiny-68m")
    finally:
        await eng.stop()


async def test_target_failure_terminates_requests_without_hanging():
    eng = Engine(FaultyBackend("target"), EngineConfig())
    await eng.start()
    try:
        seqs = [await eng.submit(GenParams(
            prompt=f"target fails {i}", max_new_tokens=32,
            draft="draft-tiny-68m", seed=i)) for i in range(3)]
        results = await asyncio.gather(*[_drain(s) for s in seqs])
        assert all(done["status"] in ("error", "finished") for _, done in results)
        assert all(s.status in TERMINAL for s in seqs)
    finally:
        await eng.stop()


async def test_draft_removed_from_the_pool_mid_flight(engine):
    """Hot-swapping the pool must not wedge an in-flight request."""
    engine.backend.register_draft(MockDraft(
        spec=DraftSpec("doomed", cost=0.1), seed=42, default_affinity=0.6))
    seq = await engine.submit(GenParams(
        prompt="the draft under me is about to vanish " * 6,
        max_new_tokens=64, draft="doomed", seed=1))
    await asyncio.sleep(0.01)
    engine.backend.remove_draft("doomed")
    _, done = await _drain(seq)
    assert done["status"] in ("finished", "error")
    assert seq.status in TERMINAL


async def test_empty_pool_rejects_auto_requests():
    backend = MockBackend()
    for spec in list(backend.list_drafts()):
        backend.remove_draft(spec.name)
    eng = Engine(backend, EngineConfig())
    await eng.start()
    try:
        with pytest.raises(ValueError, match="pool is empty"):
            await eng.submit(GenParams(prompt="nothing to draft with"))
        # target-only decoding still works with no drafts at all
        seq = await eng.submit(GenParams(
            prompt="no drafts needed", max_new_tokens=4, draft="off"))
        _, done = await _drain(seq)
        assert done["status"] == "finished"
    finally:
        await eng.stop()


# ------------------------------------------------------------- lifecycle ---
async def test_cancel_while_running_stops_generation(engine):
    seq = await engine.submit(GenParams(
        prompt="cancel me mid flight", max_new_tokens=4096,
        draft="draft-tiny-68m", seed=1))
    await asyncio.sleep(0.02)
    assert engine.cancel(seq.request_id)
    _, done = await _drain(seq)
    assert done["status"] == "cancelled"
    assert done["stats"]["generated_tokens"] < 4096


async def test_cancel_is_idempotent_and_safe_after_completion(engine):
    seq = await engine.submit(GenParams(
        prompt="short job", max_new_tokens=4, draft="draft-tiny-68m", seed=1))
    await _drain(seq)
    assert engine.cancel(seq.request_id) is False
    assert engine.cancel("no-such-request") is False


async def test_deadline_expires_a_request_that_waited_too_long():
    """A request whose deadline passes while queued is dropped at admission
    rather than served late — the caller has already given up on it."""
    eng = Engine(MockBackend(), EngineConfig())
    doomed = await eng.submit(GenParams(
        prompt="i have somewhere to be", max_new_tokens=8,
        draft="draft-tiny-68m", deadline_s=0.02, seed=2))
    await asyncio.sleep(0.05)          # deadline passes while nothing drains
    await eng.start()
    try:
        _, done = await _drain(doomed)
        assert done["status"] == "expired"
        assert done["stats"]["generated_tokens"] == 0
        assert eng.expired_requests == 1
    finally:
        await eng.stop()


async def test_deadline_expires_a_long_running_request():
    eng = Engine(MockBackend(), EngineConfig())
    await eng.start()
    try:
        seq = await eng.submit(GenParams(
            prompt="a very long generation with a short deadline",
            max_new_tokens=100_000, draft="draft-tiny-68m",
            deadline_s=0.05, seed=1))
        _, done = await _drain(seq)
        assert done["status"] == "expired"
        assert 0 < done["stats"]["generated_tokens"] < 100_000
    finally:
        await eng.stop()


async def test_queue_full_sheds_load_instead_of_growing_without_bound():
    eng = Engine(MockBackend(), EngineConfig(max_batch_size=1, max_waiting=4))
    # deliberately not started: nothing drains the queue
    for i in range(4):
        await eng.submit(GenParams(prompt=f"queued {i}", draft="draft-tiny-68m"))
    with pytest.raises(QueueFull):
        await eng.submit(GenParams(prompt="one too many", draft="draft-tiny-68m"))
    assert eng.rejected_requests == 1


async def test_eos_ends_the_request_and_suppresses_later_tokens(engine):
    """A γ-token batch can contain tokens after eos; none may be emitted."""
    backend = engine.backend
    eos = backend.eos_token_id
    seq = await engine.submit(GenParams(
        prompt="eos handling", max_new_tokens=64, draft="draft-tiny-68m", seed=1))
    tokens, done = await _drain(seq)
    if eos in tokens:
        assert tokens.index(eos) == len(tokens) - 1
        assert done["status"] == "finished"


# ------------------------------------------------------------------ load ---
async def test_mixed_workload_under_concurrency_all_terminate():
    """100 concurrent requests across every mode, draft, priority and γ."""
    eng = Engine(MockBackend(), EngineConfig(
        max_batch_size=16, kv_total_blocks=256, kv_block_size=16))
    await eng.start()
    prompts = ["def f(x): return x", "solve 4 * x = 12", "hey how are you",
               "the enzyme binds", "こんにちは世界", "a general question here"]
    drafts = ["auto", "off", "draft-tiny-68m", "draft-code-1b", "draft-general-2b"]
    try:
        seqs = []
        for i in range(100):
            seqs.append(await eng.submit(GenParams(
                prompt=prompts[i % len(prompts)],
                max_new_tokens=8 + (i % 24),
                draft=drafts[i % len(drafts)],
                mode="tree" if i % 7 == 0 and drafts[i % len(drafts)] != "off" else "chain",
                gamma=None if i % 3 else 1 + (i % 8),
                priority=i % 3,
                temperature=0.4 + (i % 5) * 0.3,
                seed=i,
            )))
        results = await asyncio.gather(*[_drain(s, timeout=60) for s in seqs])
        assert all(done["status"] == "finished" for _, done in results)
        assert all(s.status is SeqStatus.FINISHED for s in seqs)
        assert all(0 < len(tokens) <= s.params.max_new_tokens
                   for (tokens, _), s in zip(results, seqs))
        assert eng.stats()["waiting"] == 0 and eng.stats()["running"] == 0
    finally:
        await eng.stop()


async def test_identical_prompts_share_kv_prefix_blocks():
    eng = Engine(MockBackend(), EngineConfig(
        max_batch_size=8, kv_total_blocks=512, kv_block_size=4))
    await eng.start()
    try:
        prompt = "the same long shared prefix appears in every one of these requests"
        seqs = [await eng.submit(GenParams(
            prompt=prompt, max_new_tokens=8, draft="draft-tiny-68m", seed=i))
            for i in range(4)]
        await asyncio.gather(*[_drain(s) for s in seqs])
        assert eng.kv.snapshot()["shared_blocks_saved"] > 0
    finally:
        await eng.stop()


# ------------------------------------------------------------- telemetry ---
async def test_slow_subscriber_is_dropped_not_blocking(engine):
    """A stalled dashboard must never back-pressure the decode loop."""
    queue = engine.telemetry.subscribe(maxsize=4)
    seq = await engine.submit(GenParams(
        prompt="flood the subscriber", max_new_tokens=128,
        draft="draft-tiny-68m", seed=1))
    _, done = await _drain(seq)
    assert done["status"] == "finished"
    assert queue.qsize() <= 4          # bounded; oldest events dropped
    engine.telemetry.unsubscribe(queue)


def test_telemetry_snapshot_is_valid_before_any_traffic():
    from specd.telemetry import Telemetry
    snap = Telemetry().snapshot()
    assert snap["total_requests"] == 0
    assert snap["heatmap"] == {} and snap["steps_by_mode"] == {}


async def test_target_only_requests_do_not_pollute_the_heatmap(engine):
    seq = await engine.submit(GenParams(
        prompt="baseline run", max_new_tokens=8, draft="off", seed=1))
    _, done = await _drain(seq)
    assert done["stats"]["acceptance_rate"] is None
    assert engine.telemetry.snapshot()["heatmap"] == {}
