"""Draft scheduler: which draft for which prompt?

Treats draft selection as a contextual bandit where the context is the
prompt's domain. Arm reward is the *estimated speedup* of a spec-decode step
over target-only decoding:

    speedup = (accepted + 1) / (1 + gamma * draft_cost)

i.e. tokens committed per step, discounted by the draft's relative forward
cost. A draft with stellar acceptance but a heavy forward pass can lose to a
cheaper draft with decent acceptance — the bandit optimizes wall-clock, not
vanity acceptance rate. Selection is UCB1 per domain, so new/updated drafts
are automatically explored and the pool can change at runtime.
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

    def _arm(self, domain: str, draft: str) -> ArmStats:
        return self._arms.setdefault((domain, draft), ArmStats())

    def choose(self, domain: str, candidates: list[DraftSpec]) -> tuple[str, dict]:
        """Pick a draft for a request in `domain`; returns (name, explanation)."""
        if not candidates:
            raise ValueError("draft pool is empty")
        with self._lock:
            total_pulls = sum(
                self._arm(domain, c.name).pulls for c in candidates
            )
            scored = []
            for c in candidates:
                arm = self._arm(domain, c.name)
                if arm.pulls < self.min_samples:
                    # force exploration of undersampled arms
                    score, bonus = float("inf"), float("inf")
                else:
                    bonus = self.exploration * math.sqrt(
                        math.log(max(total_pulls, 2)) / arm.pulls
                    )
                    score = arm.mean_reward + bonus
                scored.append((score, arm.pulls, c))
            # among undersampled arms prefer the least-pulled (round-robin-ish)
            scored.sort(key=lambda t: (-t[0], t[1]))
            best = scored[0][2]
            explanation = {
                "domain": domain,
                "chosen": best.name,
                "policy": "ucb1-speedup",
                "arms": {
                    c.name: {
                        "pulls": self._arm(domain, c.name).pulls,
                        "mean_speedup": round(self._arm(domain, c.name).mean_reward, 4),
                        "acceptance_rate": self._arm(domain, c.name).acceptance_rate,
                    }
                    for c in candidates
                },
            }
            return best.name, explanation

    def observe(self, domain: str, draft: DraftSpec, accepted: int,
                gamma: int, proposed: int) -> None:
        """Feed back one spec-decode step's outcome."""
        speedup = (accepted + 1) / (1.0 + gamma * draft.cost)
        with self._lock:
            arm = self._arm(domain, draft.name)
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
