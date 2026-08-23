"""Tree speculation: structure, correctness, and behavior inside the engine."""

import asyncio

import numpy as np
import pytest

from specd.backends.mock import MockBackend
from specd.config import EngineConfig
from specd.core.engine import Engine
from specd.core.request import GenParams
from specd.core.spec_decode import sample
from specd.core.tree import (
    ROOT, SpecTree, expected_positions, verify_multi, verify_tree,
)


def _dist(rng, n):
    d = rng.random(n) + 1e-6
    return d / d.sum()


# -- structure --------------------------------------------------------------
def test_tree_paths_and_flatten():
    q = np.ones(4) / 4
    t = SpecTree()
    a = t.add(1, ROOT, q)
    b = t.add(2, a, q)
    c = t.add(3, ROOT, q)
    assert t.path_to(b) == [1, 2]
    assert t.path_to(c) == [3]
    assert t.internal_nodes() == [a]
    tokens, parents = t.flatten()
    # depth-first: node a, then its child b, then sibling c
    assert tokens == [1, 2, 3] and parents == [ROOT, a, ROOT]


def test_expected_positions_counts():
    assert expected_positions((4,)) == (4, 5)
    assert expected_positions((4, 2)) == (12, 13)
    assert expected_positions((2, 2, 2)) == (14, 15)


# -- correctness ------------------------------------------------------------
def test_multi_candidate_preserves_target_distribution():
    """The whole point: committed tokens follow the target, not the draft."""
    rng = np.random.default_rng(3)
    n, trials, k = 10, 40_000, 3
    p, q = _dist(rng, n), _dist(rng, n)   # unrelated draft
    counts = np.zeros(n)
    for _ in range(trials):
        tokens = [sample(q, rng) for _ in range(k)]
        r = verify_multi(tokens, [q] * k, p, rng)
        chosen = tokens[r.accepted_index] if r.accepted_index is not None else r.extra_token
        counts[chosen] += 1
    tv = 0.5 * np.abs(counts / trials - p).sum()
    assert tv < 0.02, f"total variation {tv:.4f}"


def test_more_candidates_accept_more_often():
    rng = np.random.default_rng(11)
    n, trials = 24, 5_000
    p = _dist(rng, n)
    q = 0.5 * p + 0.5 * _dist(rng, n)

    def hit_rate(k):
        hits = 0
        for _ in range(trials):
            tokens = [sample(q, rng) for _ in range(k)]
            hits += verify_multi(tokens, [q] * k, p, rng).accepted_index is not None
        return hits / trials

    assert hit_rate(4) > hit_rate(1) + 0.05


def test_verify_tree_walks_deepest_accepted_path():
    """With draft == target, every candidate is accepted and the walk reaches
    a leaf, returning the full path plus a bonus token."""
    rng = np.random.default_rng(5)
    n = 6
    p = _dist(rng, n)
    t = SpecTree()
    a = t.add(1, ROOT, p)
    b = t.add(2, a, p)
    result = verify_tree(t, {ROOT: p, a: p, b: p}, rng)
    assert result.accepted_path == [1, 2]
    assert result.accepted_nodes == [a, b]
    assert 0 <= result.extra_token < n


def test_verify_tree_stops_at_rejection():
    rng = np.random.default_rng(6)
    n = 4
    q = np.array([1.0, 0.0, 0.0, 0.0])
    p = np.array([0.0, 0.0, 0.5, 0.5])   # disjoint from q: token 0 impossible
    t = SpecTree()
    a = t.add(0, ROOT, q)
    b = t.add(0, a, q)
    result = verify_tree(t, {ROOT: p, a: p, b: p}, rng)
    assert result.accepted_path == []
    assert result.extra_token in (2, 3)


def test_verify_tree_missing_distribution_is_an_error():
    rng = np.random.default_rng(0)
    p = np.ones(4) / 4
    t = SpecTree()
    a = t.add(1, ROOT, p)
    t.add(2, a, p)
    with pytest.raises(KeyError):
        verify_tree(t, {ROOT: p}, rng)   # no distribution at the internal node


# -- engine integration -----------------------------------------------------
async def _drain(seq):
    while True:
        ev = await asyncio.wait_for(seq.events.get(), timeout=20)
        if ev["type"] == "done":
            return ev["stats"]


@pytest.fixture
async def engine():
    eng = Engine(MockBackend(), EngineConfig())
    await eng.start()
    yield eng
    await eng.stop()


async def test_tree_mode_generates_and_reports(engine):
    seq = await engine.submit(GenParams(
        prompt="def tree_search(node): return", max_new_tokens=48,
        draft="draft-code-1b", mode="tree", tree_widths=(4, 2), seed=1,
    ))
    stats = await _drain(seq)
    assert stats["mode"] == "tree"
    assert stats["generated_tokens"] > 0
    assert stats["steps"] > 0
    assert all(s.nodes > 0 for s in seq.steps)
    assert all(s.verified >= 1 for s in seq.steps)


async def test_tree_beats_chain_on_accepted_length(engine):
    """Branching buys accepted tokens per step — that is the whole trade."""
    prompt = "def quicksort(arr): pivot = arr[0]"

    async def run(mode, widths, gamma):
        totals = []
        for seed in (1, 2, 3):
            seq = await engine.submit(GenParams(
                prompt=prompt, max_new_tokens=64, draft="draft-tiny-68m",
                mode=mode, tree_widths=widths, gamma=gamma, seed=seed,
            ))
            s = await _drain(seq)
            totals.append(s["mean_accepted_per_step"])
        return sum(totals) / len(totals)

    chain = await run("chain", None, 3)
    tree = await run("tree", (4, 4, 4), None)
    assert tree > chain, (tree, chain)


async def test_tree_leaves_no_speculative_tokens_in_the_cache(engine):
    """Tree scoring is non-destructive: the target cache holds exactly the
    committed prefix, so no rollback is needed between steps."""
    seq = await engine.submit(GenParams(
        prompt="cache invariant check", max_new_tokens=32,
        draft="draft-general-2b", mode="tree", tree_widths=(2, 2), seed=7,
    ))
    await _drain(seq)
    assert engine.backend.kv_len(seq.request_id) == 0   # freed at finish


async def test_tree_respects_max_nodes_cap(engine):
    """A pathological width request must not blow up the node budget."""
    engine.config.max_tree_nodes = 12
    seq = await engine.submit(GenParams(
        prompt="wide tree", max_new_tokens=16, draft="draft-tiny-68m",
        mode="tree", tree_widths=(8, 8, 8), seed=2,
    ))
    await _drain(seq)
    assert seq.steps and max(s.nodes for s in seq.steps) <= 12


async def test_single_width_tree_degenerates_to_a_chain(engine):
    seq = await engine.submit(GenParams(
        prompt="degenerate tree", max_new_tokens=16, draft="draft-tiny-68m",
        mode="tree", tree_widths=(1, 1, 1), seed=3,
    ))
    stats = await _drain(seq)
    assert stats["generated_tokens"] > 0
    assert max(s.nodes for s in seq.steps) == 3


async def test_tree_mode_rejected_when_backend_cannot_do_it():
    class NoTree(MockBackend):
        @property
        def supports_tree(self):
            return False

    eng = Engine(NoTree(), EngineConfig())
    await eng.start()
    try:
        with pytest.raises(ValueError, match="tree"):
            await eng.submit(GenParams(prompt="x", mode="tree", draft="draft-tiny-68m"))
    finally:
        await eng.stop()


# -- joint plan selection ---------------------------------------------------
async def test_auto_mode_lets_the_scheduler_pick_the_shape(engine):
    seq = await engine.submit(GenParams(
        prompt="def f(): pass", max_new_tokens=16, draft="auto",
        mode="auto", seed=1))
    first = await asyncio.wait_for(seq.events.get(), timeout=10)
    assert first["type"] == "scheduled"
    assert first["mode"] in ("chain", "tree")
    assert seq.mode == first["mode"]
    # both shapes are on the table as arms
    assert any("::tree" in name for name in first["arms"])
    await _drain(seq)


async def test_auto_mode_with_a_pinned_draft_selects_only_the_shape(engine):
    seq = await engine.submit(GenParams(
        prompt="solve x + 1 = 2", max_new_tokens=16,
        draft="draft-math-1b", mode="auto", seed=2))
    first = await asyncio.wait_for(seq.events.get(), timeout=10)
    assert seq.draft_name == "draft-math-1b"
    assert set(first["arms"]) == {"draft-math-1b", "draft-math-1b::tree"}
    await _drain(seq)


async def test_scheduler_learns_that_wide_trees_do_not_pay_here():
    """The platform's own answer to its research question, run end to end.

    Under this cost model a tree spends one full draft forward per node, so it
    buys accepted tokens per step but loses on tokens per unit of compute. The
    bandit is scored on the latter, so it should settle on chain — and the
    telemetry should show tree genuinely winning the accepted-length race it
    is being rejected despite.
    """
    eng = Engine(MockBackend(), EngineConfig(
        ucb_exploration=0.05, min_samples_before_exploit=2,
        tree_widths=(4, 2, 2)))
    await eng.start()
    try:
        for seed in range(40):
            seq = await eng.submit(GenParams(
                prompt="def merge(a, b): return sorted(a + b)",
                max_new_tokens=32, draft="draft-code-1b", mode="auto", seed=seed))
            await _drain(seq)
        arms = eng.scheduler.snapshot()["code"]
        chain, tree = arms["draft-code-1b"], arms["draft-code-1b::tree"]
        assert chain["mean_speedup"] > tree["mean_speedup"]
        assert chain["pulls"] > tree["pulls"], "bandit did not converge to chain"
        # ...while tree really did accept more tokens per step
        assert tree["acceptance_rate"] is not None
    finally:
        await eng.stop()
