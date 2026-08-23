"""KV budget accounting, prefix sharing, admission control, preemption."""

import asyncio

import pytest

from specd.backends.mock import MockBackend
from specd.config import EngineConfig
from specd.core.engine import Engine
from specd.core.kv import KVBudget, block_count, prefix_hashes
from specd.core.request import GenParams, SeqStatus


def test_block_count_rounds_up():
    assert block_count(0, 16) == 0
    assert block_count(1, 16) == 1
    assert block_count(16, 16) == 1
    assert block_count(17, 16) == 2


def test_prefix_hashes_agree_exactly_while_the_prefix_agrees():
    a = prefix_hashes(list(range(32)), 8)
    b = prefix_hashes(list(range(16)) + [99] * 16, 8)
    assert len(a) == 4
    assert a[:2] == b[:2]        # first 16 tokens identical
    assert a[2] != b[2]          # diverges after that


def test_partial_trailing_block_is_not_hashed():
    assert len(prefix_hashes(list(range(20)), 8)) == 2   # 20 tokens -> 2 full blocks


def test_budget_accounting_and_release():
    kv = KVBudget(total_blocks=100, block_size=8)
    kv.admit("a", list(range(64)), caches=2)     # 8 blocks x 2 caches
    assert kv.used_blocks == 16
    kv.release("a")
    assert kv.used_blocks == 0 and kv.free_blocks == 100


def test_identical_prompts_share_prefix_blocks():
    kv = KVBudget(total_blocks=100, block_size=8)
    prompt = list(range(64))
    kv.admit("a", prompt)
    before = kv.used_blocks
    alloc = kv.admit("b", prompt)
    assert alloc.shared == 8
    assert kv.used_blocks == before + 16 - 8
    assert kv.snapshot()["shared_blocks_saved"] == 8


def test_releasing_one_sharer_keeps_the_prefix_for_the_other():
    kv = KVBudget(total_blocks=100, block_size=8)
    prompt = list(range(64))
    kv.admit("a", prompt)
    kv.admit("b", prompt)
    kv.release("a")
    assert kv.snapshot()["unique_prefix_blocks"] == 8
    kv.release("b")
    assert kv.snapshot()["unique_prefix_blocks"] == 0


def test_admission_is_refused_when_the_pool_is_exhausted():
    kv = KVBudget(total_blocks=8, block_size=8)
    assert kv.can_admit(32, caches=2) is True     # 4 blocks x 2 = 8, exactly fits
    kv.admit("a", list(range(32)), caches=2)
    assert kv.can_admit(8, caches=2) is False


def test_disabled_budget_admits_anything():
    kv = KVBudget(total_blocks=1, block_size=8, enabled=False)
    assert kv.can_admit(10**6, caches=4)


def test_victim_is_the_newest_lowest_priority_sequence():
    kv = KVBudget(total_blocks=1000, block_size=8)
    kv.admit("old-high", list(range(16)), priority=5)
    kv.admit("old-low", list(range(16)), priority=0)
    kv.admit("new-low", list(range(16)), priority=0)
    kv.admit("new-high", list(range(16)), priority=5)
    assert kv.pick_victim() == "new-low"
    kv.preempt("new-low")
    assert kv.pick_victim() == "old-low"
    assert kv.snapshot()["preemptions"] == 1


def test_victim_selection_respects_exclusions():
    kv = KVBudget()
    kv.admit("a", list(range(16)))
    assert kv.pick_victim(exclude={"a"}) is None


def test_growing_a_sequence_updates_its_footprint():
    kv = KVBudget(total_blocks=100, block_size=8)
    kv.admit("a", list(range(8)), caches=1)
    assert kv.used_blocks == 1
    kv.grow("a", 40)
    assert kv.used_blocks == 5


# -- engine integration -----------------------------------------------------
async def _drain(seq):
    while True:
        ev = await asyncio.wait_for(seq.events.get(), timeout=30)
        if ev["type"] == "done":
            return ev["stats"]


async def test_tight_budget_forces_preemption_but_every_request_completes():
    """Memory pressure must degrade throughput, never correctness: preempted
    sequences resume from their committed tokens and still finish."""
    eng = Engine(MockBackend(), EngineConfig(
        kv_total_blocks=24, kv_block_size=8, max_batch_size=8, default_gamma=4))
    await eng.start()
    try:
        seqs = [await eng.submit(GenParams(
            prompt=f"pressure test number {i} with some words to tokenize",
            max_new_tokens=24, draft="draft-tiny-68m", seed=i))
            for i in range(8)]
        stats = await asyncio.gather(*[_drain(s) for s in seqs])
        assert all(s["status"] if "status" in s else True for s in stats)
        assert all(seq.status is SeqStatus.FINISHED for seq in seqs)
        assert all(s["generated_tokens"] > 0 for s in stats)
        assert eng.kv.preemptions > 0, "the budget was never actually tight"
    finally:
        await eng.stop()


async def test_preempted_sequence_keeps_its_committed_tokens():
    eng = Engine(MockBackend(), EngineConfig(
        kv_total_blocks=16, kv_block_size=8, max_batch_size=4))
    await eng.start()
    try:
        seqs = [await eng.submit(GenParams(
            prompt=f"keep my tokens {i} across a preemption event",
            max_new_tokens=32, draft="draft-tiny-68m", seed=100 + i))
            for i in range(4)]
        stats = await asyncio.gather(*[_drain(s) for s in seqs])
        for seq, st in zip(seqs, stats):
            # tokens survive eviction; only the caches are rebuilt
            assert seq.num_generated == st["generated_tokens"] > 0
        assert any(s["preemptions"] > 0 for s in stats)
    finally:
        await eng.stop()


async def test_high_priority_requests_are_admitted_first():
    eng = Engine(MockBackend(), EngineConfig(max_batch_size=1))
    await eng.start()
    try:
        low = [await eng.submit(GenParams(
            prompt=f"low priority job {i}", max_new_tokens=8,
            draft="draft-tiny-68m", priority=0, seed=i)) for i in range(4)]
        urgent = await eng.submit(GenParams(
            prompt="urgent job", max_new_tokens=8,
            draft="draft-tiny-68m", priority=10, seed=99))
        await asyncio.gather(_drain(urgent), *[_drain(s) for s in low])
        # the urgent request jumped the queue despite arriving last
        assert urgent.started_at <= max(s.started_at for s in low)
    finally:
        await eng.stop()


async def test_engine_reports_kv_state():
    eng = Engine(MockBackend(), EngineConfig(kv_total_blocks=64, kv_block_size=8))
    await eng.start()
    try:
        seq = await eng.submit(GenParams(
            prompt="report my blocks", max_new_tokens=8, draft="draft-tiny-68m"))
        await _drain(seq)
        snap = eng.kv.snapshot()
        assert snap["total_blocks"] == 64
        assert snap["used_blocks"] == 0     # released on completion
    finally:
        await eng.stop()
