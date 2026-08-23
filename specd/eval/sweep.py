"""Offline sweep: measure which draft wins for which prompt, and what routing buys.

The online bandit answers "which draft for which prompt" while serving. This
harness answers the same question offline and exactly, by running every
(prompt, draft) pair through the engine and recording acceptance and speedup.
The result is the ground truth the online policy can be scored against:

    oracle      best draft per prompt, chosen with hindsight — the ceiling
    per-domain  best draft per domain (what the scheduler can learn) — the
                realistic target, and the number that says whether
                domain-level routing is worth anything at all
    best-static one draft for all traffic — the baseline spec-decode ships with
    worst-static the same, chosen badly — the cost of guessing wrong

If per-domain routing does not beat best-static by a meaningful margin on a
workload, routing is not buying anything there, and that is a result worth
having rather than an assumption worth shipping.
"""

from __future__ import annotations

import asyncio
import json
import statistics
from dataclasses import asdict, dataclass, field

from specd.backends.base import ModelBackend
from specd.backends.mock import MockBackend
from specd.config import EngineConfig
from specd.core.engine import Engine
from specd.core.request import GenParams
from specd.domains import classify


@dataclass
class SweepCell:
    prompt: str
    domain: str
    draft: str
    acceptance_rate: float
    mean_accepted_per_step: float
    speedup: float          # estimated vs target-only, in target-pass units
    steps: int
    generated: int


@dataclass
class SweepReport:
    cells: list[SweepCell] = field(default_factory=list)
    policies: dict[str, float] = field(default_factory=dict)
    per_domain_best: dict[str, str] = field(default_factory=dict)
    matrix: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(
            {
                "policies": self.policies,
                "per_domain_best": self.per_domain_best,
                "matrix": self.matrix,
                "cells": [asdict(c) for c in self.cells],
            },
            indent=indent,
        )

    def table(self) -> str:
        """Acceptance matrix as fixed-width text (draft × domain)."""
        domains = sorted({d for row in self.matrix.values() for d in row})
        width = max((len(d) for d in self.matrix), default=10) + 2
        header = "draft".ljust(width) + "".join(f"{d:>14}" for d in domains)
        lines = [header, "-" * len(header)]
        for draft in sorted(self.matrix):
            row = draft.ljust(width)
            for dom in domains:
                v = self.matrix[draft].get(dom)
                row += f"{v:>14.3f}" if v is not None else f"{'-':>14}"
            lines.append(row)
        lines.append("")
        for name, value in self.policies.items():
            lines.append(f"{name:<26} mean speedup {value:.3f}")
        return "\n".join(lines)


DEFAULT_PROMPTS = [
    "def binary_search(arr, target): while lo < hi:",
    "import numpy as np def softmax(x): return np.exp(x)",
    "class TreeNode: def __init__(self, val): self.val = val",
    "SELECT user_id FROM orders WHERE total > 100 GROUP BY",
    "solve the equation 3 * x + 7 = 22 for x",
    "the derivative of sin(x) * cos(x) with respect to x",
    "probability that two dice sum to 7 equals",
    "prove the theorem by induction on n where",
    "the enzyme catalyzes the reaction because the molecule",
    "in quantum physics the experiment demonstrates that",
    "the protein folds into a structure that the genome",
    "hey there can you tell me about your day",
    "hello please recommend a good movie to watch",
    "thanks so much what do you think about jazz music",
    "the weather tomorrow will most likely be",
    "a brief history of the ancient city and its people",
]


async def run_sweep(
    prompts: list[str] | None = None,
    backend: ModelBackend | None = None,
    max_new_tokens: int = 96,
    repeats: int = 2,
    gamma: int = 4,
    seed0: int = 1000,
) -> SweepReport:
    """Run every (prompt, draft) pair and score the routing policies."""
    prompts = prompts or DEFAULT_PROMPTS
    backend = backend or MockBackend()
    engine = Engine(backend, EngineConfig(default_gamma=gamma))
    await engine.start()
    try:
        pool = [d for d in backend.list_drafts()]
        cells: list[SweepCell] = []
        for p_i, prompt in enumerate(prompts):
            domain = classify(prompt)
            for draft in pool:
                accs, spds, steps, gens = [], [], 0, 0
                for r in range(repeats):
                    seq = await engine.submit(GenParams(
                        prompt=prompt, max_new_tokens=max_new_tokens,
                        draft=draft.name, gamma=gamma,
                        seed=seed0 + p_i * 100 + r,
                    ))
                    stats = await _await_stats(seq)
                    if not stats["steps"]:
                        continue
                    acc = stats["acceptance_rate"] or 0.0
                    accs.append(acc)
                    # tokens committed per target pass, discounted by draft cost
                    spds.append(
                        (stats["mean_accepted_per_step"] + 1) / (1 + gamma * draft.cost)
                    )
                    steps += stats["steps"]
                    gens += stats["generated_tokens"]
                if not accs:
                    continue
                cells.append(SweepCell(
                    prompt=prompt, domain=domain, draft=draft.name,
                    acceptance_rate=round(statistics.fmean(accs), 4),
                    mean_accepted_per_step=round(
                        statistics.fmean(spds) * (1 + gamma * draft.cost) - 1, 4),
                    speedup=round(statistics.fmean(spds), 4),
                    steps=steps, generated=gens,
                ))
        return _score(cells)
    finally:
        await engine.stop()


async def _await_stats(seq) -> dict:
    while True:
        event = await asyncio.wait_for(seq.events.get(), timeout=60)
        if event["type"] == "done":
            return event["stats"]


def _score(cells: list[SweepCell]) -> SweepReport:
    report = SweepReport(cells=cells)
    if not cells:
        return report

    by_prompt: dict[str, dict[str, float]] = {}
    by_domain: dict[str, dict[str, list[float]]] = {}
    by_draft: dict[str, list[float]] = {}
    acc_matrix: dict[str, dict[str, list[float]]] = {}

    for c in cells:
        by_prompt.setdefault(c.prompt, {})[c.draft] = c.speedup
        by_domain.setdefault(c.domain, {}).setdefault(c.draft, []).append(c.speedup)
        by_draft.setdefault(c.draft, []).append(c.speedup)
        acc_matrix.setdefault(c.draft, {}).setdefault(c.domain, []).append(c.acceptance_rate)

    report.matrix = {
        draft: {dom: round(statistics.fmean(v), 4) for dom, v in doms.items()}
        for draft, doms in acc_matrix.items()
    }
    report.per_domain_best = {
        dom: max(drafts, key=lambda d: statistics.fmean(drafts[d]))
        for dom, drafts in by_domain.items()
    }

    oracle = statistics.fmean(max(d.values()) for d in by_prompt.values())
    per_domain = statistics.fmean(
        by_prompt[c.prompt][report.per_domain_best[c.domain]]
        for c in cells if c.draft == report.per_domain_best[c.domain]
    )
    static_means = {d: statistics.fmean(v) for d, v in by_draft.items()}
    report.policies = {
        "oracle_per_prompt": round(oracle, 4),
        "routed_per_domain": round(per_domain, 4),
        "best_static_draft": round(max(static_means.values()), 4),
        "worst_static_draft": round(min(static_means.values()), 4),
        "routing_gain_vs_best_static": round(
            per_domain / max(static_means.values()) - 1, 4),
    }
    return report


def main() -> None:  # pragma: no cover - CLI
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--json", help="write the full report to this path")
    args = ap.parse_args()

    report = asyncio.run(run_sweep(
        max_new_tokens=args.max_new_tokens, repeats=args.repeats, gamma=args.gamma))
    print(report.table())
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(report.to_json())
        print(f"\nfull report -> {args.json}")


if __name__ == "__main__":  # pragma: no cover
    main()
