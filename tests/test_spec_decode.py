"""Correctness of the rejection-sampling core.

The load-bearing property of speculative decoding: the committed-token
distribution must equal the target distribution regardless of the draft.
"""

import numpy as np
import pytest

from specd.core.spec_decode import VerifyResult, sample, verify


def _rand_dist(rng, n):
    d = rng.random(n) + 1e-6
    return d / d.sum()


def test_identical_dists_accept_everything():
    rng = np.random.default_rng(0)
    n = 16
    p = _rand_dist(rng, n)
    proposed = [sample(p, rng) for _ in range(4)]
    result = verify(proposed, [p] * 4, [p] * 5, rng)
    assert result.all_accepted and result.num_accepted == 4


def test_disjoint_dists_reject_first():
    rng = np.random.default_rng(1)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    p = np.array([0.0, 0.0, 0.5, 0.5])
    result = verify([0], [q], [p, p], rng)
    assert result.num_accepted == 0
    assert result.extra_token in (2, 3)  # resampled from residual = p


def test_output_distribution_matches_target():
    """Empirical distribution of the first committed token == target dist,
    even with a badly-matched draft (total variation < 2%)."""
    rng = np.random.default_rng(42)
    n, trials = 12, 60_000
    p = _rand_dist(rng, n)
    q = _rand_dist(rng, n)          # unrelated draft distribution
    counts = np.zeros(n)
    for _ in range(trials):
        x = sample(q, rng)
        r = verify([x], [q], [p, p], rng)
        first = x if r.num_accepted >= 1 else r.extra_token
        counts[first] += 1
    tv = 0.5 * np.abs(counts / trials - p).sum()
    assert tv < 0.02, f"total variation {tv:.4f}"


def test_acceptance_rate_scales_with_draft_quality():
    rng = np.random.default_rng(7)
    n, trials = 32, 4_000
    p = _rand_dist(rng, n)

    def run(q):
        accepted = 0
        for _ in range(trials):
            x = sample(q, rng)
            accepted += verify([x], [q], [p, p], rng).num_accepted
        return accepted / trials

    good = run(0.9 * p + 0.1 * _rand_dist(rng, n))
    bad = run(_rand_dist(rng, n))
    assert good > bad + 0.15


def test_verify_shape_validation():
    rng = np.random.default_rng(0)
    p = np.ones(4) / 4
    with pytest.raises(AssertionError):
        verify([1, 2], [p, p], [p, p], rng)  # needs gamma+1 target dists


def test_result_type():
    rng = np.random.default_rng(0)
    p = np.ones(4) / 4
    r = verify([1], [p], [p, p], rng)
    assert isinstance(r, VerifyResult)
