"""Eval-suite tests: held-out split, needle placement, ppl windows.

Torch-free where possible (split + placement are pure); the scoring test
auto-skips without torch, matching the repo convention.
"""

import json

import numpy as np
import pytest

from troc.data.split import held_out_split


# --------------------------------------------------------------------------- #
# held-out split
# --------------------------------------------------------------------------- #
def _docs(n=3000):
    return [{"key": f"k{i}", "lang": ["en", "hi", "ne"][i % 3]} for i in range(n)]


def test_split_deterministic_and_disjoint():
    docs = _docs()
    t1, e1 = held_out_split(docs, frac=0.02, seed=13)
    t2, e2 = held_out_split(docs, frac=0.02, seed=13)
    k = lambda xs: [d["key"] for d in xs]
    assert k(t1) == k(t2) and k(e1) == k(e2)
    assert not set(k(t1)) & set(k(e1))
    assert len(t1) + len(e1) == len(docs)


def test_split_stratifies_languages():
    _, e = held_out_split(_docs(), frac=0.02, seed=13)
    assert {d["lang"] for d in e} == {"en", "hi", "ne"}


def test_split_tiny_group_stays_train():
    tiny = [{"key": f"t{i}", "lang": "xx"} for i in range(5)]
    train, ev = held_out_split(tiny, frac=0.5)
    assert len(ev) == 0 and len(train) == 5


def test_split_stable_when_docs_added():
    docs = _docs(500)
    _, e1 = held_out_split(docs, frac=0.02, seed=13)
    keys1 = {d["key"] for d in e1}
    docs2 = docs + [{"key": f"new{i}", "lang": "en"} for i in range(50)]
    _, e2 = held_out_split(docs2, frac=0.02, seed=13)
    keys2 = {d["key"] for d in e2} & {d["key"] for d in docs}
    assert keys1 == keys2, "existing doc moved across the split"


def test_split_rejects_bad_frac():
    with pytest.raises(ValueError):
        held_out_split(_docs(30), frac=0.0)


# --------------------------------------------------------------------------- #
# needle placement (pure)
# --------------------------------------------------------------------------- #
def test_insert_needle_full_length_and_span():
    from evals.needle import insert_needle

    hay = list(range(10_000))
    needle = [900, 901, 902]
    for depth in (0.0, 0.5, 1.0):
        window, s, e = insert_needle(hay, needle, depth, seq_len=512)
        assert len(window) == 512
        assert window[s:e] == needle
        assert e - s == len(needle)


def test_insert_needle_depth_positions():
    from evals.needle import insert_needle

    hay = list(range(5_000))
    needle = [7, 7]
    w0, s0, _ = insert_needle(hay, needle, 0.0, 256)
    w1, s1, _ = insert_needle(hay, needle, 1.0, 256)
    assert s0 == 0, "depth 0 → needle at window start"
    assert s1 == 256 - 2, "depth 1 → needle at window end"
    assert w0[s0:s0 + 2] == [7, 7] and w1[s1:s1 + 2] == [7, 7]


def test_insert_needle_rejects_bad_args():
    from evals.needle import insert_needle

    with pytest.raises(ValueError):
        insert_needle([1, 2], [3], depth=1.5, seq_len=8)
    with pytest.raises(ValueError):
        insert_needle([1, 2], [3] * 9, depth=0.5, seq_len=8)


def test_recovery_and_recall_rate():
    from evals.needle import recall_rate, recovery

    assert recovery(2.0, 1.0) == pytest.approx(1.0)
    assert recovery(1.0, 2.0) == pytest.approx(-1.0)
    assert recall_rate([0.5, -0.1, 0.2, -3.0]) == 0.5
    assert recall_rate([]) == 0.0
    assert recall_rate([0.0], threshold=0.0) == 0.0  # strict inequality


# --------------------------------------------------------------------------- #
# ppl windows (numpy)
# --------------------------------------------------------------------------- #
def test_iter_windows_shapes_and_tail_drop():
    from evals.ppl import iter_windows

    arr = np.arange(1010, dtype=np.int64)   # 1010 tokens, seq 100 → 10 full
    wins = list(iter_windows(arr, seq=100, batch=4))
    assert sum(w.size for w in wins) == 1000          # tail 10 dropped
    assert all(w.shape[1] == 100 for w in wins)
    # content integrity: first window is arr[:100]
    assert np.array_equal(wins[0][0], arr[:100])
    # too-short array → nothing
    assert list(iter_windows(np.arange(50), seq=100)) == []


# --------------------------------------------------------------------------- #
# eval_shards end-to-end (torch-gated)
# --------------------------------------------------------------------------- #
def test_eval_shards_random_model_finite(tmp_path):
    torch = pytest.importorskip("torch", reason="torch not installed")
    from evals.ppl import eval_shards
    from troc.model import TROCTiny, tiny_config

    # two tiny shards of random tokens
    paths = []
    for i in range(2):
        p = tmp_path / f"shard{i}.bin"
        np.random.RandomState(i).randint(512, 1024, size=300).astype(
            np.uint16).tofile(p)
        paths.append(p)
    cfg = tiny_config(vocab_size=1024)
    model = TROCTiny(cfg).eval()
    res = eval_shards(model, cfg, paths, "uint16", seq=64, device="cpu",
                      max_tokens=10_000)
    assert res["tokens"] > 0
    assert np.isfinite(res["ppl"]) and res["ppl"] > 1.0
    # max_tokens cap respected
    capped = eval_shards(model, cfg, paths, "uint16", seq=64, device="cpu",
                         max_tokens=63)
    assert capped["tokens"] == 0 or capped["tokens"] <= 64 * 8  # ≤ cap+1 batch
