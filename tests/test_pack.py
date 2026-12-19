"""Tests for tokenizer training, packing, and the trainer's data/WSD core."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from troc.config import EOS_ID, RESERVED
from troc.data.pack import (
    corpus_stats,
    encode_doc,
    load_shard,
    load_tokenizer,
    pack_sequences,
    train_tokenizer,
    vocab_size_for,
)

SAMPLE_DOCS = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "नेपाल एक सुन्दर देश हो यहाँ हिमालय पर्वत छ राजधानी काठमाडौँ हो ।",
    "Machine learning models process sequences of tokens using attention.",
    "Die Geschichte der Mathematik reicht bis in die Antike zurück.",
    "एक छोटी बालकथा जो बच्चों को सिखाती है कि मेहनत का फल मीठा होता है ।",
] * 40


@pytest.fixture(scope="module")
def sp(tmp_path_factory):
    prefix = tmp_path_factory.mktemp("tok") / "tokenizer"
    model = train_tokenizer(SAMPLE_DOCS, prefix, vocab_size=300)
    return load_tokenizer(model)


def test_encode_uses_reserved_offset_and_eos(sp):
    ids = encode_doc(sp, "the quick brown fox")
    assert ids[-1] == EOS_ID
    body = ids[:-1]                      # everything but the EOS terminator
    assert all(i >= RESERVED for i in body)
    # learned pieces map below vocab_size_for
    assert max(body) < vocab_size_for(sp)


def test_train_tokenizer_multilingual(sp):
    # devanagari text must not be all-unk
    ids = encode_doc(sp, "नेपाल एक सुन्दर देश हो")
    unk = RESERVED  # unk_id=0 → model id RESERVED
    real = [i for i in ids if i != unk and i != EOS_ID]
    assert len(real) >= 5


def test_pack_roundtrip(tmp_path, sp):
    seqs = [encode_doc(sp, d) for d in SAMPLE_DOCS[:80]]
    man = pack_sequences(seqs, tmp_path / "shards",
                         vocab_size_for(sp), shard_tokens=2000)
    assert man["num_shards"] >= 2
    assert man["dtype"] == "uint16"
    assert man["total_tokens"] == sum(s["tokens"] for s in man["shards"])

    # reload shard 0 and compare against the concatenation it came from
    first = load_shard(tmp_path / "shards" / man["shards"][0]["path"], man["dtype"])
    expect = np.concatenate([np.asarray(s, dtype=np.uint16) for s in seqs])
    n = man["shards"][0]["tokens"]
    assert np.array_equal(first, expect[:n])

    # manifest lives next to shards/ and stats agree
    assert (tmp_path / "pack_manifest.json").is_file()
    stats = corpus_stats(man)
    assert stats["total_tokens"] == man["total_tokens"]


def test_pack_vocab_size_gates_uint32(tmp_path, sp):
    seqs = [[RESERVED + i for i in range(10)] for _ in range(5)]
    man = pack_sequences(seqs, tmp_path / "s", vocab_size=70000,
                         shard_tokens=10_000)
    assert man["dtype"] == "uint32"


# --------------------------------------------------------------------------- #
# trainer core (import the kernel module directly — no torch at module level)
# --------------------------------------------------------------------------- #
def _load_train_module():
    path = Path(__file__).resolve().parent.parent / "kernels" / "train" / "train.py"
    spec = importlib.util.spec_from_file_location("troc_train_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["troc_train_kernel"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_wsd_schedule():
    mod = _load_train_module()
    warmup, total, base = 10, 100, 3e-4
    # warmup ramps
    assert mod.wsd_lr(0, warmup, total, base) < base
    assert mod.wsd_lr(warmup - 1, warmup, total, base) == pytest.approx(base)
    # stable plateau
    assert mod.wsd_lr(50, warmup, total, base) == pytest.approx(base)
    # decay tail hits ~10% of base at the end
    end = mod.wsd_lr(total - 1, warmup, total, base)
    assert end == pytest.approx(base * 0.1, rel=0.05)
    # monotone in the decay region
    vals = [mod.wsd_lr(s, warmup, total, base) for s in range(90, 100)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_shardpool_deterministic_batches(tmp_path, sp):
    mod = _load_train_module()
    # pack a small corpus for the pool
    seqs = [encode_doc(sp, d) for d in SAMPLE_DOCS[:60]]
    pack_sequences(seqs, tmp_path / "shards", vocab_size_for(sp),
                   shard_tokens=4000)
    pool = mod.ShardPool(tmp_path)
    assert pool.total_tokens > mod.SEQ

    mod.SEQ, mod.BATCH, mod.SEED = 64, 2, 7   # isolate from env defaults
    a_in, a_tg = pool.batch(42)
    b_in, b_tg = pool.batch(42)
    assert a_in == b_in and a_tg == b_tg       # same step → identical batch
    c_in, _ = pool.batch(43)
    assert c_in != a_in                        # different step → different draw
    assert all(len(r) == 64 for r in a_in)
    # targets are inputs shifted by one (next-token)
    assert a_tg[0][:-1] == a_in[0][1:]


def test_shardpool_rank_streams_deterministic(tmp_path, sp):
    """TPU replicas each draw their own stream: (seed, step, rank) is a
    pure function — same rank resumes identically, ranks differ."""
    mod = _load_train_module()
    seqs = [encode_doc(sp, d) for d in SAMPLE_DOCS[:60]]
    pack_sequences(seqs, tmp_path / "shards", vocab_size_for(sp),
                   shard_tokens=4000)
    pool = mod.ShardPool(tmp_path)
    mod.SEQ, mod.BATCH, mod.SEED = 64, 2, 7   # isolate from env defaults

    r0a, _ = pool.batch(42, rank=0)
    r0b, _ = pool.batch(42, rank=0)
    r1, _ = pool.batch(42, rank=1)
    assert r0a == r0b            # same (step, rank) → identical (resume-safe)
    assert r1 != r0a             # replicas draw different rows
    assert all(len(r) == 64 for r in r1)


def test_trainer_scores_unshifted_targets():
    """Regression guard for the t+2 bug: models shift inside forward
    (ARCH §7 next-token), so the kernel must call model(x, targets=x).
    A pre-shifted targets pair would train on t+2 — never reintroduce."""
    import inspect

    mod = _load_train_module()
    src = inspect.getsource(mod.train_loop)
    assert "targets=x" in src
    assert "targets=y" not in src
    assert "pool.batch(step, rank=rank)" in src   # per-replica data streams


def test_refusal_and_pool_flip():
    mod = _load_train_module()
    assert mod.parse_refusal("Error: maximum weekly gpu quota exceeded") == "gpu"
    assert mod.parse_refusal("maximum weekly tpu quota reached") == "tpu"
    assert mod.parse_refusal("connection timed out") is None
    assert mod.flip_pool("RUNNING_GPU") == "RUNNING_TPU"
    assert mod.flip_pool("RUNNING_TPU") == "WAITING_RESET"
    assert mod.flip_pool("WAITING_RESET") == "WAITING_RESET"


def test_sample_text_masks_reserved_and_is_deterministic():
    """Generation deliverable: reserved rows never sampled, EOS-stop legal,
    identical seed → identical text (works cache-free for TROCTiny)."""
    torch = pytest.importorskip(
        "torch", reason="torch not installed (spikes run it on Kaggle)")

    mod = _load_train_module()
    from troc.model import TROCTiny, tiny_config

    torch.manual_seed(0)
    m = TROCTiny(tiny_config(vocab_size=600)).eval()
    dev = torch.device("cpu")
    prompt = [512, 513, 514]

    noamp = lambda: mod._NoAmp()             # amp_ctx is a FACTORY
    got1 = mod.sample_text(m, prompt, dev, noamp,
                           max_new=16, temperature=0.8, seed=7)
    got2 = mod.sample_text(m, prompt, dev, noamp,
                           max_new=16, temperature=0.8, seed=7)
    assert got1 == got2                      # deterministic under seed
    assert 0 <= len(got1) <= 16              # EOS may stop early
    assert all(512 <= i < 600 for i in got1) # reserved rows masked
    assert m.training is False               # was eval → stays eval


def test_restore_prior_output_is_noop_off_kaggle(monkeypatch):
    """No /kaggle → return before touching subprocess (local/CI safety)."""
    import subprocess
    if Path("/kaggle").exists():
        pytest.skip("host unexpectedly has /kaggle")
    mod = _load_train_module()
    monkeypatch.setattr(mod, "TROC_KERNEL_SLUG", "user/kernel")

    def _boom(*a, **k):
        raise AssertionError("subprocess must not run off-Kaggle")

    monkeypatch.setattr(subprocess, "run", _boom)
    assert mod._restore_prior_output() is None
