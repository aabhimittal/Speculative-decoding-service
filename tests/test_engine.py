import asyncio

import pytest

from specd.backends.mock import MockBackend
from specd.config import EngineConfig
from specd.core.engine import Engine
from specd.core.request import GenParams, SeqStatus


async def _drain(seq) -> tuple[list[dict], dict]:
    tokens, done = [], None
    while True:
        ev = await asyncio.wait_for(seq.events.get(), timeout=10)
        if ev["type"] == "token":
            tokens.append(ev)
        elif ev["type"] == "done":
            done = ev
            break
    return tokens, done


@pytest.fixture
async def engine():
    eng = Engine(MockBackend(), EngineConfig())
    await eng.start()
    yield eng
    await eng.stop()


async def test_generates_requested_tokens(engine):
    seq = await engine.submit(GenParams(
        prompt="hello there friend", max_new_tokens=24,
        draft="draft-general-2b", seed=1,
    ))
    tokens, done = await _drain(seq)
    assert done["status"] == "finished"
    stats = done["stats"]
    assert 0 < len(tokens) <= 24
    assert stats["draft"] == "draft-general-2b"
    assert stats["proposed_tokens"] > 0
    assert 0.0 <= stats["acceptance_rate"] <= 1.0
    # committed tokens beyond limit must be trimmed
    assert seq.num_generated <= 24


async def test_target_only_baseline(engine):
    seq = await engine.submit(GenParams(
        prompt="plain decoding", max_new_tokens=8, draft="off", seed=2,
    ))
    tokens, done = await _drain(seq)
    assert done["stats"]["draft"] is None
    assert done["stats"]["proposed_tokens"] == 0
    assert len(tokens) <= 8


async def test_unknown_draft_rejected(engine):
    with pytest.raises(KeyError):
        await engine.submit(GenParams(prompt="x", draft="nope"))


async def test_auto_uses_scheduler_and_reports_choice(engine):
    seq = await engine.submit(GenParams(
        prompt="def foo(): return 1", max_new_tokens=8, draft="auto", seed=3,
    ))
    first = await asyncio.wait_for(seq.events.get(), timeout=10)
    assert first["type"] == "scheduled"
    assert first["domain"] == "code"
    assert seq.draft_name in {d.name for d in engine.backend.list_drafts()}
    await _drain(seq)


async def test_concurrent_requests_batch_together(engine):
    seqs = [
        await engine.submit(GenParams(
            prompt=f"request number {i} words {i}", max_new_tokens=16,
            draft="draft-chat-350m", seed=10 + i,
        ))
        for i in range(6)
    ]
    results = await asyncio.gather(*[_drain(s) for s in seqs])
    assert all(done["status"] == "finished" for _, done in results)
    # all were active in the same engine; telemetry saw steps from each
    assert engine.telemetry.snapshot()["total_requests"] == 6


async def test_specialist_beats_tiny_in_its_domain(engine):
    """Empirical acceptance: code-specialized draft ≫ tiny draft on code."""
    prompt = "def merge(a, b): return sorted(a + b)"

    async def acc(draft, seed):
        seq = await engine.submit(GenParams(
            prompt=prompt, max_new_tokens=64, draft=draft, seed=seed,
        ))
        _, done = await _drain(seq)
        return done["stats"]["acceptance_rate"]

    good = sum([await acc("draft-code-1b", s) for s in (1, 2, 3)]) / 3
    bad = sum([await acc("draft-tiny-68m", s) for s in (1, 2, 3)]) / 3
    assert good > bad + 0.1, (good, bad)


async def test_cancel_waiting_request():
    eng = Engine(MockBackend(), EngineConfig())
    # not started: submission stays queued, so cancel hits a waiting sequence
    seq = await eng.submit(GenParams(prompt="queued", max_new_tokens=8))
    assert eng.cancel(seq.request_id)
    await eng.start()
    _, done = await _drain(seq)
    assert done["status"] == SeqStatus.CANCELLED.value
    await eng.stop()


async def test_deterministic_with_seed(engine):
    """Reproducibility holds for a fixed (seed, draft, γ, mode).

    γ must be pinned: the adaptive controller moves it as it learns, and a
    different γ draws a different number of samples from the RNG, so the token
    stream legitimately differs. What must NOT change with γ is the
    *distribution* those tokens come from — see
    test_output_distribution_invariant_to_speculation_settings.
    """
    async def run():
        seq = await engine.submit(GenParams(
            prompt="determinism check", max_new_tokens=16,
            draft="draft-general-2b", seed=1234, gamma=4,
        ))
        tokens, _ = await _drain(seq)
        return [t["token_id"] for t in tokens]

    assert await run() == await run()


async def test_kv_freed_after_finish(engine):
    seq = await engine.submit(GenParams(
        prompt="free my cache", max_new_tokens=8, draft="draft-tiny-68m", seed=5,
    ))
    await _drain(seq)
    assert engine.backend.kv_len(seq.request_id) == 0
