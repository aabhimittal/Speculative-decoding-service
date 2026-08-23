"""Draft circuit breaking and failover."""

import asyncio

import pytest

from specd.backends.mock import MockBackend, MockDraft
from specd.backends.base import DraftSpec
from specd.config import EngineConfig
from specd.core.engine import Engine
from specd.core.request import GenParams
from specd.health import BreakerState, HealthMonitor


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_healthy_draft_stays_closed():
    hm = HealthMonitor(min_window=4)
    for _ in range(20):
        hm.record_step("d", proposed=4, accepted=3)
    assert hm.available("d")
    assert hm.snapshot()["d"]["state"] == BreakerState.CLOSED.value


def test_collapsed_acceptance_trips_the_breaker():
    hm = HealthMonitor(min_window=8, acceptance_floor=0.1)
    for _ in range(20):
        hm.record_step("d", proposed=8, accepted=0)
    assert not hm.available("d")
    assert hm.snapshot()["d"]["state"] == BreakerState.OPEN.value


def test_acceptance_just_above_the_floor_does_not_trip():
    hm = HealthMonitor(min_window=8, acceptance_floor=0.05)
    for _ in range(40):
        hm.record_step("d", proposed=10, accepted=1)   # 0.10 > floor
    assert hm.available("d")


def test_consecutive_errors_trip_immediately():
    hm = HealthMonitor(consecutive_error_trip=3)
    hm.record_error("d")
    hm.record_error("d")
    assert hm.available("d")
    hm.record_error("d")
    assert not hm.available("d")


def test_a_good_step_clears_the_consecutive_error_run():
    hm = HealthMonitor(consecutive_error_trip=3, min_window=100)
    hm.record_error("d")
    hm.record_error("d")
    hm.record_step("d", proposed=4, accepted=4)
    hm.record_error("d")
    hm.record_error("d")
    assert hm.available("d")


def test_cooldown_moves_to_half_open_then_closes_on_good_probes():
    clock = FakeClock()
    hm = HealthMonitor(min_window=4, acceptance_floor=0.1, cooldown_s=30.0, probes=2)
    hm._clock = clock
    for _ in range(10):
        hm.record_step("d", proposed=4, accepted=0)
    assert not hm.available("d")

    clock.t = 31.0
    assert hm.available("d")                                   # half-open
    assert hm.snapshot()["d"]["state"] == BreakerState.HALF_OPEN.value
    hm.record_step("d", proposed=4, accepted=4)
    hm.record_step("d", proposed=4, accepted=4)
    assert hm.snapshot()["d"]["state"] == BreakerState.CLOSED.value


def test_a_failing_probe_reopens_the_breaker():
    clock = FakeClock()
    hm = HealthMonitor(min_window=2, acceptance_floor=0.1, cooldown_s=10.0, probes=3)
    hm._clock = clock
    for _ in range(6):
        hm.record_step("d", proposed=4, accepted=0)
    clock.t = 11.0
    assert hm.available("d")
    for _ in range(3):
        hm.record_step("d", proposed=4, accepted=0)
    assert hm.snapshot()["d"]["state"] == BreakerState.OPEN.value
    assert hm.snapshot()["d"]["trips"] == 2


def test_filter_pool_never_returns_nothing():
    """Every draft broken is still better than refusing to serve: output stays
    correct either way, only throughput suffers."""
    hm = HealthMonitor(min_window=2, acceptance_floor=0.5)
    for name in ("a", "b"):
        for _ in range(10):
            hm.record_step(name, proposed=4, accepted=0)
    assert hm.filter_pool(["a", "b"]) == ["a", "b"]


def test_reset_clears_state():
    hm = HealthMonitor(min_window=2, acceptance_floor=0.5)
    for _ in range(10):
        hm.record_step("d", proposed=4, accepted=0)
    assert not hm.available("d")
    hm.reset("d")
    assert hm.available("d")


# -- engine integration -----------------------------------------------------
async def _drain(seq):
    while True:
        ev = await asyncio.wait_for(seq.events.get(), timeout=20)
        if ev["type"] == "done":
            return ev["stats"]


async def test_scheduler_skips_a_broken_draft():
    backend = MockBackend()
    eng = Engine(backend, EngineConfig())
    eng.health.reset("draft-code-1b")
    for _ in range(40):
        eng.health.record_error("draft-code-1b")
    await eng.start()
    try:
        for seed in range(6):
            seq = await eng.submit(GenParams(
                prompt="def f(): pass", max_new_tokens=8, draft="auto", seed=seed))
            await _drain(seq)
            assert seq.draft_name != "draft-code-1b"
    finally:
        await eng.stop()


async def test_explicit_request_fails_over_to_a_healthy_draft():
    eng = Engine(MockBackend(), EngineConfig())
    for _ in range(40):
        eng.health.record_error("draft-math-1b")
    await eng.start()
    try:
        seq = await eng.submit(GenParams(
            prompt="solve 2 + 2 = x", max_new_tokens=8,
            draft="draft-math-1b", seed=1))
        first = await asyncio.wait_for(seq.events.get(), timeout=10)
        assert first["type"] == "draft_fallback"
        assert first["requested"] == "draft-math-1b"
        assert seq.draft_name != "draft-math-1b"
        await _drain(seq)
    finally:
        await eng.stop()


async def test_health_disabled_leaves_a_broken_draft_in_service():
    eng = Engine(MockBackend(), EngineConfig(health_enabled=False))
    for _ in range(40):
        eng.health.record_error("draft-math-1b")
    await eng.start()
    try:
        seq = await eng.submit(GenParams(
            prompt="solve 2 + 2 = x", max_new_tokens=8,
            draft="draft-math-1b", seed=1))
        await _drain(seq)
        assert seq.draft_name == "draft-math-1b"
    finally:
        await eng.stop()
