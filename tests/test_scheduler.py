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
