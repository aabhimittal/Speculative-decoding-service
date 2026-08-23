"""Online γ (speculation depth) control.

γ is usually a static config knob, but the optimal value is a function of the
acceptance rate, which varies by draft *and* by prompt domain — and drifts as
traffic changes. Too small and the target pass is under-used; too large and
most drafted tokens are thrown away while still costing draft forwards.

For chain speculation with per-token acceptance α, the expected number of
tokens committed per step is a truncated geometric series:

    E[tokens | γ] = (1 - α^(γ+1)) / (1 - α)

and the step costs one target pass plus γ draft passes, i.e. 1 + γ·c in
target-equivalents. The controller maximizes E[tokens]/cost over γ ∈ [1, γmax]
using an EMA estimate of α, per (draft, domain). Estimates start optimistic so
a new arm is not prematurely pinned to γ=1, and γ only moves once the arm has
enough samples to be worth trusting.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


def expected_tokens(alpha: float, gamma: int) -> float:
    """Expected committed tokens for a γ-token chain at acceptance α."""
    if alpha >= 1.0:
        return gamma + 1.0
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def optimal_gamma(alpha: float, cost: float, gamma_max: int) -> tuple[int, float]:
    """Best γ and its expected speedup for acceptance α and draft cost c."""
    best_g, best_v = 1, -1.0
    for g in range(1, max(gamma_max, 1) + 1):
        value = expected_tokens(alpha, g) / (1.0 + g * cost)
        if value > best_v + 1e-12:
            best_g, best_v = g, value
    return best_g, best_v


@dataclass
class AlphaEstimate:
    alpha: float = 0.7          # optimistic prior: explore deeper chains first
    samples: int = 0
    proposed: int = 0
    accepted: int = 0


@dataclass
class AdaptiveGamma:
    """Per-(draft, domain) γ controller."""

    gamma_max: int = 16
    default_gamma: int = 4
    ema_alpha: float = 0.1
    min_samples: int = 8        # steps before γ is allowed to move off default
    enabled: bool = True
    _est: dict[tuple[str, str], AlphaEstimate] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def _entry(self, draft: str, domain: str) -> AlphaEstimate:
        return self._est.setdefault((draft, domain), AlphaEstimate())

    def gamma_for(self, draft: str, domain: str, cost: float) -> int:
        if not self.enabled:
            return self.default_gamma
        with self._lock:
            est = self._entry(draft, domain)
            if est.samples < self.min_samples:
                return self.default_gamma
            gamma, _ = optimal_gamma(est.alpha, cost, self.gamma_max)
            return gamma

    def observe(self, draft: str, domain: str, proposed: int, accepted: int) -> None:
        """Feed one step. α is the per-token acceptance rate, not the run length."""
        if proposed <= 0:
            return
        rate = accepted / proposed
        with self._lock:
            est = self._entry(draft, domain)
            est.alpha = (1 - self.ema_alpha) * est.alpha + self.ema_alpha * rate
            est.samples += 1
            est.proposed += proposed
            est.accepted += accepted

    def snapshot(self, costs: dict[str, float] | None = None) -> dict:
        costs = costs or {}
        with self._lock:
            out: dict[str, dict] = {}
            for (draft, domain), est in self._est.items():
                cost = costs.get(draft, 0.15)
                gamma, speedup = optimal_gamma(est.alpha, cost, self.gamma_max)
                out.setdefault(draft, {})[domain] = {
                    "alpha": round(est.alpha, 4),
                    "samples": est.samples,
                    "gamma": gamma if est.samples >= self.min_samples else self.default_gamma,
                    "expected_speedup": round(speedup, 4),
                    "warmed_up": est.samples >= self.min_samples,
                }
            return out

    def state_dict(self) -> dict:
        with self._lock:
            return {
                f"{d}|{dom}": {"alpha": e.alpha, "samples": e.samples,
                               "proposed": e.proposed, "accepted": e.accepted}
                for (d, dom), e in self._est.items()
            }

    def load_state_dict(self, state: dict) -> None:
        with self._lock:
            for key, v in state.items():
                draft, _, domain = key.partition("|")
                self._est[(draft, domain)] = AlphaEstimate(
                    alpha=float(v["alpha"]), samples=int(v["samples"]),
                    proposed=int(v.get("proposed", 0)),
                    accepted=int(v.get("accepted", 0)),
                )
