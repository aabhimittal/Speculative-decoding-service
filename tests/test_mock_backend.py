import numpy as np

from specd.backends.mock import DEFAULT_POOL, MockBackend


def test_tokenize_detokenize_roundtrip_shape():
    b = MockBackend()
    ids = b.tokenize("hello world foo")
    assert len(ids) == 3 and all(0 < i < b.vocab_size for i in ids)
    assert len(b.detokenize(ids).split()) == 3


def test_target_extend_is_deterministic_and_causal():
    b1, b2 = MockBackend(), MockBackend()
    rows1 = b1.target_extend("s", [5, 6, 7], 1.0)
    rows2 = b2.target_extend("s", [5, 6, 7], 1.0)
    np.testing.assert_allclose(rows1, rows2)
    # incremental extension must match the one-shot pass (KV consistency)
    b3 = MockBackend()
    a = b3.target_extend("s", [5, 6], 1.0)
    c = b3.target_extend("s", [7], 1.0)
    np.testing.assert_allclose(rows1[:2], a)
    np.testing.assert_allclose(rows1[2], c[0])


def test_truncate_rolls_back_cache():
    b = MockBackend()
    b.target_extend("s", [1, 2, 3, 4], 1.0)
    b.truncate("s", 2)
    assert b.kv_len("s") == 2
    # re-extending after rollback matches a fresh pass over the same prefix
    fresh = MockBackend()
    expected = fresh.target_extend("s", [1, 2, 9], 1.0)
    got = b.target_extend("s", [9], 1.0)
    np.testing.assert_allclose(expected[2], got[0])


def test_affinity_orders_draft_agreement():
    """Higher affinity ⇒ draft dist closer to target dist (in TV distance)."""
    b = MockBackend()
    b.note_sequence("s", {"domain": "code"})
    ctx = [10, 20, 30]
    target = b.target_extend("s", ctx, 1.0)[-1]
    tv = {}
    for name in ("draft-code-1b", "draft-tiny-68m"):
        q = b.draft_extend(name, "s", ctx, 1.0)
        tv[name] = 0.5 * np.abs(q - target).sum()
    assert tv["draft-code-1b"] < tv["draft-tiny-68m"]


def test_free_clears_all_state():
    b = MockBackend()
    b.target_extend("s", [1, 2], 1.0)
    b.draft_extend(DEFAULT_POOL[0].spec.name, "s", [1, 2], 1.0)
    b.free("s")
    assert b.kv_len("s") == 0
