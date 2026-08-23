"""Adaptive speculation depth."""

import asyncio

import pytest

from specd.adaptive import AdaptiveGamma, expected_tokens, optimal_gamma
from specd.backends.mock import MockBackend
from specd.config import EngineConfig
from specd.core.engine import Engine
from specd.core.request import GenParams


def test_expected_tokens_is_the_truncated_geometric_series():
    assert expected_tokens(0.0, 4) == pytest.approx(1.0)     # nothing accepted
    assert expected_tokens(1.0, 4) == pytest.approx(5.0)     # everything accepted
    assert expected_tokens(0.5, 2) == pytest.approx(1 + 0.5 + 0.25)


def test_optimal_gamma_grows_with_acceptance():
    gammas = [optimal_gamma(a, 0.15, 16)[0] for a in (0.1, 0.4, 0.7, 0.9, 0.98)]
    assert gammas == sorted(gammas)
    assert gammas[0] == 1 and gammas[-1] > gammas[0]


def test_optimal_gamma_shrinks_as_the_draft_gets_expensive():
    cheap, _ = optimal_gamma(0.8, 0.02, 16)
    pricey, _ = optimal_gamma(0.8, 0.60, 16)
    assert cheap > pricey


def test_gamma_is_capped_by_gamma_max():
    assert optimal_gamma(0.999, 0.01, 4)[0] == 4


def test_controller_holds_default_until_warmed_up():
    ctl = AdaptiveGamma(default_gamma=4, min_samples=5, gamma_max=16)
    for _ in range(4):
        ctl.observe("d", "code", proposed=4, accepted=4)
        assert ctl.gamma_for("d", "code", 0.1) == 4      # still the default
    ctl.observe("d", "code", proposed=4, accepted=4)
    assert ctl.gamma_for("d", "code", 0.1) > 4           # high α -> go deeper


def test_controller_backs_off_on_a_bad_draft():
    ctl = AdaptiveGamma(default_gamma=8, min_samples=3, gamma_max=16, ema_alpha=0.5)
    for _ in range(20):
        ctl.observe("bad", "code", proposed=8, accepted=0)
    assert ctl.gamma_for("bad", "code", 0.2) == 1


def test_estimates_are_per_draft_and_per_domain():
    ctl = AdaptiveGamma(min_samples=2, ema_alpha=0.6, gamma_max=16)
    for _ in range(10):
        ctl.observe("d", "code", proposed=4, accepted=4)
        ctl.observe("d", "chat", proposed=4, accepted=0)
    assert ctl.gamma_for("d", "code", 0.1) > ctl.gamma_for("d", "chat", 0.1)


def test_disabled_controller_always_returns_the_default():
    ctl = AdaptiveGamma(default_gamma=6, enabled=False, min_samples=1)
    for _ in range(20):
        ctl.observe("d", "code", proposed=6, accepted=6)
    assert ctl.gamma_for("d", "code", 0.1) == 6


def test_zero_proposed_is_ignored():
    ctl = AdaptiveGamma(min_samples=1)
    ctl.observe("d", "code", proposed=0, accepted=0)
    assert ctl.snapshot() == {}


def test_state_roundtrip():
    ctl = AdaptiveGamma(min_samples=2)
    for _ in range(6):
        ctl.observe("d", "code", proposed=4, accepted=3)
    restored = AdaptiveGamma(min_samples=2)
    restored.load_state_dict(ctl.state_dict())
    assert restored.snapshot() == ctl.snapshot()


async def test_engine_tunes_gamma_from_live_traffic():
    """A high-acceptance draft should end up speculating deeper than a poor one."""
    eng = Engine(MockBackend(), EngineConfig(
        default_gamma=4, adaptive_min_samples=4, max_gamma=16))
    await eng.start()
    try:
        for draft, prompt in (("draft-code-1b", "def f(x): return x + 1"),
                              ("draft-tiny-68m", "def f(x): return x + 1")):
            for seed in range(4):
                seq = await eng.submit(GenParams(
                    prompt=prompt, max_new_tokens=64, draft=draft, seed=seed))
                while True:
                    ev = await asyncio.wait_for(seq.events.get(), timeout=20)
                    if ev["type"] == "done":
                        break
        snap = eng.adaptive.snapshot({d.name: d.cost for d in eng.backend.list_drafts()})
        good = snap["draft-code-1b"]["code"]
        weak = snap["draft-tiny-68m"]["code"]
        assert good["warmed_up"] and weak["warmed_up"]
        assert good["alpha"] > weak["alpha"]
        assert good["gamma"] >= weak["gamma"]
    finally:
        await eng.stop()
