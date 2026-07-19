"""Speculative-decoding rejection sampling (Leviathan et al. 2023).

Pure math, no engine state: given the draft's proposal distributions q_i, the
proposed tokens x_i, and the target's verification distributions p_i, decide
the accepted prefix and produce the corrective token. The output distribution
is provably identical to sampling the target model directly — the draft only
changes *how fast* tokens are produced, never *which* distribution they come
from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sample(dist: np.ndarray, rng: np.random.Generator) -> int:
    """Sample a token id from a probability vector."""
    return int(rng.choice(len(dist), p=dist / dist.sum()))


@dataclass(frozen=True)
class VerifyResult:
    num_accepted: int      # length of accepted prefix of the proposal
    extra_token: int       # resampled (on rejection) or bonus (on full accept)
    all_accepted: bool


def verify(
    proposed: list[int],
    q_dists: list[np.ndarray],
    p_dists: list[np.ndarray],
    rng: np.random.Generator,
) -> VerifyResult:
    """Run the accept/reject chain over a γ-token proposal.

    `q_dists[i]` is the draft distribution x_i was sampled from; `p_dists`
    has γ+1 rows: p(.|ctx + x_<i) for i in 0..γ. Token x_i is accepted with
    probability min(1, p_i[x_i]/q_i[x_i]); on the first rejection the token
    is resampled from the residual norm(max(p_i - q_i, 0)), which is exactly
    what makes the scheme distribution-preserving.
    """
    gamma = len(proposed)
    assert len(q_dists) == gamma and len(p_dists) == gamma + 1
    for i in range(gamma):
        x = proposed[i]
        p_x, q_x = float(p_dists[i][x]), float(q_dists[i][x])
        if q_x > 0.0 and rng.random() < min(1.0, p_x / q_x):
            continue
        residual = np.maximum(p_dists[i] - q_dists[i], 0.0)
        total = residual.sum()
        source = residual / total if total > 1e-12 else p_dists[i]
        return VerifyResult(i, sample(source, rng), False)
    return VerifyResult(gamma, sample(p_dists[gamma], rng), True)
