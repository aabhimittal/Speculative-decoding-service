"""The offline research harness: does domain routing actually buy anything?"""

import pytest

from specd.backends.mock import MockBackend
from specd.eval.sweep import DEFAULT_PROMPTS, SweepReport, run_sweep


@pytest.fixture(scope="module")
async def report():
    return await run_sweep(prompts=DEFAULT_PROMPTS[:8], max_new_tokens=32, repeats=1)


async def test_sweep_covers_every_prompt_and_draft(report):
    drafts = {d.name for d in MockBackend().list_drafts()}
    assert {c.draft for c in report.cells} == drafts
    assert len({c.prompt for c in report.cells}) == 8


async def test_specialists_win_their_own_domain(report):
    """The ground truth the online bandit is supposed to rediscover."""
    assert report.per_domain_best["code"] == "draft-code-1b"
    assert report.per_domain_best["math"] == "draft-math-1b"


async def test_routing_beats_the_best_single_static_draft(report):
    p = report.policies
    assert p["routed_per_domain"] > p["best_static_draft"]
    assert p["oracle_per_prompt"] >= p["routed_per_domain"]
    assert p["best_static_draft"] > p["worst_static_draft"]
    assert p["routing_gain_vs_best_static"] > 0


async def test_acceptance_matrix_is_well_formed(report):
    for draft, domains in report.matrix.items():
        for domain, value in domains.items():
            assert 0.0 <= value <= 1.0, (draft, domain, value)


async def test_report_serializes_and_tabulates(report):
    assert "policies" in report.to_json()
    table = report.table()
    assert "draft-code-1b" in table and "mean speedup" in table


def test_empty_sweep_degrades_gracefully():
    empty = SweepReport()
    assert empty.policies == {} and empty.table().startswith("draft")
