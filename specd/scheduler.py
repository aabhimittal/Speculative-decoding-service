"""Scheduler: which draft — and which speculation shape — for which prompt?

Treats the choice as a contextual bandit whose context is the prompt's domain.
An arm is a *plan*: a draft plus a speculation mode (a linear γ-chain or a
branching candidate tree). Arm reward is the estimated speedup of one step
over target-only decoding:

    speedup = (tokens committed) / (estimated compute in target-pass units)

Compute counts the target pass, every draft forward, and — for trees — the
extra verified positions. That denominator is what makes the comparison
honest: branching reliably raises accepted-tokens-per-step, but it also costs
a draft forward per node, and a draft with stellar acceptance but a heavy
forward pass can lose outright to a cheap one. The bandit optimizes
wall-clock, not vanity acceptance rate, and will happily conclude that a
wider tree is not worth it.

Selection is UCB1 per domain, so new or changed arms are explored
automatically and the pool can be edited at runtime. Chain arms are keyed by
the bare draft name and tree arms by "draft::tree", so a pool that never uses
trees has exactly the arm set it had before modes existed.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

from specd.backends.base import DraftSpec


@dataclass
class ArmStats:
    pulls: int = 0
    reward_sum: float = 0.0
    accepted_sum: int = 0
    proposed_sum: int = 0

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / self.pulls if self.pulls else 0.0

    @property
    def acceptance_rate(self) -> float | None:
        return self.accepted_sum / self.proposed_sum if self.proposed_sum else None


@dataclass
class DraftScheduler:
    exploration: float = 0.35
    min_samples: int = 3
    # (domain, draft_name) -> stats
    _arms: dict[tuple[str, str], ArmStats] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @staticmethod
    def arm_name(draft: str, mode: str = "chain") -> str:
        """Arm identity for a (draft, mode) plan."""
        return draft if mode == "chain" else f"{draft}::{mode}"

    def _arm(self, domain: str, draft: str) -> ArmStats:
        return self._arms.setdefault((domain, draft), ArmStats())

    def _rank(self, domain: str, arms: list[str]) -> list[tuple[float, int, str]]:
        """UCB1 scores for a set of arm names. Caller holds the lock."""
        total_pulls = sum(self._arm(domain, a).pulls for a in arms)
        scored = []
        for name in arms:
            arm = self._arm(domain, name)
            if arm.pulls < self.min_samples:
                score = float("inf")           # force exploration
            else:
                score = arm.mean_reward + self.exploration * math.sqrt(
                    math.log(max(total_pulls, 2)) / arm.pulls
                )
            scored.append((score, arm.pulls, name))
        # among undersampled arms prefer the least-pulled (round-robin-ish)
        scored.sort(key=lambda t: (-t[0], t[1]))
        return scored

    def choose(self, domain: str, candidates: list[DraftSpec],
               allowed: set[str] | None = None) -> tuple[str, dict]:
        """Pick a draft for a request in `domain`; returns (name, explanation).

        `allowed` restricts selection to healthy drafts (see `specd.health`);
        an empty intersection falls back to the full pool rather than failing
        the request — a degraded draft still produces correct output.
        """
        if not candidates:
            raise ValueError("draft pool is empty")
        if allowed is not None:
            filtered = [c for c in candidates if c.name in allowed]
            candidates = filtered or candidates
        with self._lock:
            best = self._rank(domain, [c.name for c in candidates])[0][2]
            return best, self._explain(domain, [c.name for c in candidates], best)

    def choose_plan(self, domain: str, candidates: list[DraftSpec],
                    modes: tuple[str, ...] = ("chain",),
                    allowed: set[str] | None = None,
                    draft: str | None = None) -> tuple[str, str, dict]:
        """Pick a (draft, mode) plan. Returns (draft_name, mode, explanation).

        `draft` pins the draft and selects only the mode, which is what an
        explicit `"draft": "draft-x", "mode": "auto"` request asks for.
        """
        if not candidates:
            raise ValueError("draft pool is empty")
        if draft is not None:
            pool = [c for c in candidates if c.name == draft]
            if not pool:
                raise KeyError(f"unknown draft {draft!r}")
        else:
            pool = candidates
            if allowed is not None:
                pool = [c for c in pool if c.name in allowed] or candidates

        plans = {self.arm_name(c.name, m): (c.name, m) for c in pool for m in modes}
        with self._lock:
            best_arm = self._rank(domain, list(plans))[0][2]
            explanation = self._explain(domain, list(plans), best_arm)
        chosen_draft, chosen_mode = plans[best_arm]
        explanation["mode"] = chosen_mode
        return chosen_draft, chosen_mode, explanation

    def _explain(self, domain: str, arms: list[str], chosen: str) -> dict:
        """Caller holds the lock (or is single-threaded on a snapshot)."""
        return {
            "domain": domain,
            "chosen": chosen,
            "policy": "ucb1-speedup",
            "arms": {
                name: {
                    "pulls": self._arm(domain, name).pulls,
                    "mean_speedup": round(self._arm(domain, name).mean_reward, 4),
                    "acceptance_rate": self._arm(domain, name).acceptance_rate,
                }
                for name in arms
            },
        }

    def observe(self, domain: str, draft: DraftSpec, accepted: int,
                gamma: int, proposed: int, cost_units: float | None = None,
                mode: str = "chain") -> None:
        """Feed back one speculation step's outcome.

        `cost_units` is the step's estimated compute in target-pass units.
        Chain speculation defaults to 1 + γ·draft_cost; tree speculation passes
        its own figure, which also counts the extra verified positions — so
        chain and tree arms are scored on the same scale and compete directly.
        """
        if cost_units is None:
            cost_units = 1.0 + gamma * draft.cost
        speedup = (accepted + 1) / max(cost_units, 1e-6)
        with self._lock:
            arm = self._arm(domain, self.arm_name(draft.name, mode))
            arm.pulls += 1
            arm.reward_sum += speedup
            arm.accepted_sum += accepted
            arm.proposed_sum += proposed

    def snapshot(self) -> dict:
        with self._lock:
            out: dict[str, dict] = {}
            for (domain, draft), arm in self._arms.items():
                out.setdefault(domain, {})[draft] = {
                    "pulls": arm.pulls,
                    "mean_speedup": round(arm.mean_reward, 4),
                    "acceptance_rate": arm.acceptance_rate,
                }
            return out

    # -- persistence --------------------------------------------------------
    def state_dict(self) -> dict:
        with self._lock:
            return {
                f"{domain}|{draft}": {
                    "pulls": arm.pulls, "reward_sum": arm.reward_sum,
                    "accepted_sum": arm.accepted_sum, "proposed_sum": arm.proposed_sum,
                }
                for (domain, draft), arm in self._arms.items()
            }

    def load_state_dict(self, state: dict) -> None:
        with self._lock:
            for key, v in state.items():
                domain, _, draft = key.partition("|")
                self._arms[(domain, draft)] = ArmStats(
                    pulls=int(v["pulls"]), reward_sum=float(v["reward_sum"]),
                    accepted_sum=int(v.get("accepted_sum", 0)),
                    proposed_sum=int(v.get("proposed_sum", 0)),
                )
