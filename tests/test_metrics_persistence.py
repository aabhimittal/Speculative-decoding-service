"""Prometheus exposition and durable learned state."""

import json

import pytest

from specd.adaptive import AdaptiveGamma
from specd.backends.base import DraftSpec
from specd import metrics, persistence
from specd.core.kv import KVBudget
from specd.health import HealthMonitor
from specd.scheduler import DraftScheduler
from specd.telemetry import Telemetry

SPEC = DraftSpec("draft-a", cost=0.2)


def _populated():
    tel, sched = Telemetry(), DraftScheduler(min_samples=1)
    adapt, health, kv = AdaptiveGamma(min_samples=1), HealthMonitor(), KVBudget()
    for _ in range(5):
        tel.record_step(request_id="r", draft="draft-a", domain="code",
                        proposed=4, accepted=3, cost_units=1.8)
        sched.observe("code", SPEC, accepted=3, gamma=4, proposed=4)
        adapt.observe("draft-a", "code", proposed=4, accepted=3)
        health.record_step("draft-a", proposed=4, accepted=3)
    kv.admit("s", list(range(64)))
    return tel, sched, adapt, health, kv


def test_metrics_render_expected_series():
    tel, sched, adapt, health, kv = _populated()
    text = metrics.render(telemetry=tel, scheduler=sched, adaptive=adapt,
                          health=health, kv=kv, engine_stats={"running": 2})
    for name in ("specd_uptime_seconds", "specd_acceptance_rate",
                 "specd_scheduler_mean_speedup", "specd_adaptive_gamma",
                 "specd_draft_breaker_open", "specd_kv_blocks_used",
                 "specd_engine_running"):
        assert name in text, name
    assert 'draft="draft-a",domain="code"' in text
    # every non-comment line must be `name{labels} value`
    for line in text.splitlines():
        if line and not line.startswith("#"):
            assert len(line.rsplit(" ", 1)) == 2 and line.rsplit(" ", 1)[1]


def test_metrics_render_with_nothing_recorded():
    text = metrics.render(telemetry=Telemetry(), scheduler=DraftScheduler())
    assert "specd_requests_total 0" in text
    assert "None" not in text          # unset values are omitted, not printed


def test_label_values_are_escaped():
    tel = Telemetry()
    tel.record_step(request_id="r", draft='weird"name\\', domain="code",
                    proposed=2, accepted=1)
    text = metrics.render(telemetry=tel, scheduler=DraftScheduler())
    assert 'draft="weird\\"name\\\\"' in text


def test_state_roundtrip_through_disk(tmp_path):
    _, sched, adapt, _, _ = _populated()
    path = tmp_path / "nested" / "state.json"
    persistence.save_state(path, sched, adapt)

    fresh_sched, fresh_adapt = DraftScheduler(min_samples=1), AdaptiveGamma(min_samples=1)
    assert persistence.load_state(path, fresh_sched, fresh_adapt) is True
    assert fresh_sched.snapshot() == sched.snapshot()
    assert fresh_adapt.snapshot() == adapt.snapshot()


def test_restored_bandit_keeps_its_preference(tmp_path):
    """The point of persistence: a restart must not re-explore from scratch."""
    good, bad = DraftSpec("good", cost=0.1), DraftSpec("bad", cost=0.1)
    sched, adapt = DraftScheduler(min_samples=1, exploration=0.01), AdaptiveGamma()
    for _ in range(30):
        sched.observe("code", good, accepted=4, gamma=4, proposed=4)
        sched.observe("code", bad, accepted=0, gamma=4, proposed=4)
    path = tmp_path / "state.json"
    persistence.save_state(path, sched, adapt)

    restored = DraftScheduler(min_samples=1, exploration=0.01)
    persistence.load_state(path, restored, AdaptiveGamma())
    assert restored.choose("code", [good, bad])[0] == "good"


def test_missing_state_file_is_a_cold_start(tmp_path):
    assert persistence.load_state(tmp_path / "absent.json",
                                  DraftScheduler(), AdaptiveGamma()) is False


def test_corrupt_state_file_never_takes_the_service_down(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{not json at all")
    assert persistence.load_state(path, DraftScheduler(), AdaptiveGamma()) is False


def test_state_from_a_future_schema_is_ignored(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"version": 999, "scheduler": {}, "adaptive": {}}))
    assert persistence.load_state(path, DraftScheduler(), AdaptiveGamma()) is False


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path):
    _, sched, adapt, _, _ = _populated()
    path = tmp_path / "state.json"
    persistence.save_state(path, sched, adapt)
    persistence.save_state(path, sched, adapt)
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]
