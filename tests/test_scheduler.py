import pytest

from specd.backends.base import DraftSpec
from specd.scheduler import DraftScheduler

FAST = DraftSpec("fast", cost=0.05)
SLOW = DraftSpec("slow-strong", cost=0.4)
POOL = [FAST, SLOW]


def test_explores_undersampled_arms_first():
    s = DraftScheduler(min_samples=3)
    seen = set()
    for _ in range(6):
        name, _ = s.choose("code", POOL)
        seen.add(name)
        spec = FAST if name == "fast" else SLOW
        s.observe("code", spec, accepted=2, gamma=4, proposed=4)
    assert seen == {"fast", "slow-strong"}


def test_converges_to_best_speedup_arm():
    s = DraftScheduler(min_samples=2, exploration=0.2)
    # fast draft: acceptance 2/4 but tiny cost -> speedup (2+1)/(1+4*.05)=2.5
    # slow draft: acceptance 3/4 but heavy   -> speedup (3+1)/(1+4*.4)=1.54
    for _ in range(40):
        name, _ = s.choose("chat", POOL)
        if name == "fast":
            s.observe("chat", FAST, accepted=2, gamma=4, proposed=4)
        else:
            s.observe("chat", SLOW, accepted=3, gamma=4, proposed=4)
    picks = [s.choose("chat", POOL)[0] for _ in range(10)]
    # choose() without observe doesn't change stats; all picks identical
    assert set(picks) == {"fast"}


def test_domains_are_independent():
    s = DraftScheduler(min_samples=1, exploration=0.01)
    s.observe("code", FAST, accepted=4, gamma=4, proposed=4)
    s.observe("code", SLOW, accepted=0, gamma=4, proposed=4)
    s.observe("math", FAST, accepted=0, gamma=4, proposed=4)
    s.observe("math", SLOW, accepted=4, gamma=4, proposed=4)
    assert s.choose("code", POOL)[0] == "fast"
    assert s.choose("math", POOL)[0] == "slow-strong"


def test_snapshot_and_explanation_shape():
    s = DraftScheduler(min_samples=1)
    s.observe("code", FAST, accepted=3, gamma=4, proposed=4)
    name, explanation = s.choose("code", POOL)
    assert explanation["policy"] == "ucb1-speedup"
    assert set(explanation["arms"]) == {"fast", "slow-strong"}
    snap = s.snapshot()
    assert snap["code"]["fast"]["pulls"] >= 1
    assert snap["code"]["fast"]["acceptance_rate"] == 0.75


# -- joint (draft, mode) plan selection -------------------------------------
def test_arm_naming_keeps_chain_arms_backwards_compatible():
    s = DraftScheduler()
    assert s.arm_name("d", "chain") == "d"
    assert s.arm_name("d", "tree") == "d::tree"


def test_choose_plan_explores_every_draft_and_mode():
    s = DraftScheduler(min_samples=2)
    seen = set()
    for _ in range(12):
        draft, mode, _ = s.choose_plan("code", POOL, modes=("chain", "tree"))
        seen.add((draft, mode))
        spec = FAST if draft == "fast" else SLOW
        s.observe("code", spec, accepted=2, gamma=4, proposed=4, mode=mode)
    assert seen == {("fast", "chain"), ("fast", "tree"),
                    ("slow-strong", "chain"), ("slow-strong", "tree")}


def test_choose_plan_prefers_the_cheaper_shape_for_the_same_gain():
    """Branching that does not pay for its extra draft forwards must lose."""
    s = DraftScheduler(min_samples=2, exploration=0.05)
    for _ in range(40):
        draft, mode, _ = s.choose_plan("code", [FAST], modes=("chain", "tree"))
        if mode == "chain":
            # 2 accepted for 1 + 4*0.05 = 1.2 units
            s.observe("code", FAST, accepted=2, gamma=4, proposed=4,
                      cost_units=1.2, mode="chain")
        else:
            # 3 accepted, but 12 nodes of draft forwards: 2.4 units
            s.observe("code", FAST, accepted=3, gamma=3, proposed=3,
                      cost_units=2.4, mode="tree")
    picks = [s.choose_plan("code", [FAST], modes=("chain", "tree"))[1]
             for _ in range(5)]
    assert set(picks) == {"chain"}


def test_choose_plan_picks_tree_when_branching_actually_pays():
    s = DraftScheduler(min_samples=2, exploration=0.05)
    for _ in range(40):
        draft, mode, _ = s.choose_plan("chat", [FAST], modes=("chain", "tree"))
        if mode == "chain":
            s.observe("chat", FAST, accepted=1, gamma=4, proposed=4,
                      cost_units=1.2, mode="chain")
        else:
            s.observe("chat", FAST, accepted=5, gamma=4, proposed=4,
                      cost_units=1.5, mode="tree")
    assert s.choose_plan("chat", [FAST], modes=("chain", "tree"))[1] == "tree"


def test_choose_plan_can_pin_the_draft_and_select_only_the_mode():
    s = DraftScheduler(min_samples=1)
    draft, mode, explanation = s.choose_plan(
        "code", POOL, modes=("chain", "tree"), draft="slow-strong")
    assert draft == "slow-strong" and mode in ("chain", "tree")
    assert set(explanation["arms"]) == {"slow-strong", "slow-strong::tree"}


def test_choose_plan_rejects_an_unknown_pinned_draft():
    s = DraftScheduler()
    with pytest.raises(KeyError):
        s.choose_plan("code", POOL, draft="ghost")


def test_choose_plan_respects_health_filtering():
    s = DraftScheduler(min_samples=1)
    draft, _, _ = s.choose_plan("code", POOL, modes=("chain",), allowed={"fast"})
    assert draft == "fast"


def test_tree_and_chain_arms_are_scored_independently():
    s = DraftScheduler(min_samples=1, exploration=0.0)
    s.observe("code", FAST, accepted=4, gamma=4, proposed=4, mode="chain")
    s.observe("code", FAST, accepted=0, gamma=4, proposed=4, mode="tree")
    snap = s.snapshot()["code"]
    assert snap["fast"]["mean_speedup"] > snap["fast::tree"]["mean_speedup"]
