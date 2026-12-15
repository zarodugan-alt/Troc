"""Phase-1 data pipeline tests (pure stdlib — run anywhere)."""

import pytest

from troc.data import (
    BLOCKED_SOURCES,
    SOURCES,
    chars_per_token,
    detect_script,
    fertility_gate,
    fertility_report,
    get_source,
    is_junk,
    jaccard_est,
    minhash_sig,
    near_dup_groups,
    normalize_text,
    quality_score,
    shingle,
    strip_gutenberg,
    tokens_of,
)
from troc.data.manifest import append_manifest, verify_manifest, write_shard

# --------------------------------------------------------------------------- #
# sources
# --------------------------------------------------------------------------- #
def test_sources_registry_integrity():
    assert len(SOURCES) >= 4
    ids = set(SOURCES)
    assert len(ids) == len(SOURCES)
    for s in SOURCES.values():
        assert s.license, f"{s.id} has no license"
        assert s.url.startswith("https://")
        assert s.langs


def test_blocked_sources_enforced():
    for bad in BLOCKED_SOURCES:
        with pytest.raises(PermissionError):
            get_source(bad)
    with pytest.raises(KeyError):
        get_source("not-a-source")


# --------------------------------------------------------------------------- #
# clean
# --------------------------------------------------------------------------- #
GUT_SAMPLE = (
    "The Project Gutenberg eBook of Sample Title\n\n"
    "*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE TITLE ***\n\n"
    "Chapter one. " + "It was a dark and stormy night. " * 100 +
    "\n\n*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE TITLE ***\n"
    "Trailing footer junk that must disappear."
)


def test_gutenberg_strip():
    cleaned = strip_gutenberg(GUT_SAMPLE)
    assert "START OF THE PROJECT" not in cleaned
    assert "Trailing footer junk" not in cleaned
    assert "Chapter one." in cleaned


def test_gutenberg_strip_identity_when_absent():
    t = "Just a normal book text without markers."
    assert strip_gutenberg(t) == t


def test_normalize_removes_controls_and_zero_width():
    raw = "Hello​\x00World\r\n\r\n\r\nNext line"
    out = normalize_text(raw)
    assert "\x00" not in out and "​" not in out and "\r" not in out
    assert "\n\n\n" not in out
    assert "HelloWorld" in out  # zero-width removed, no space invented


def test_quality_and_junk():
    good = "Chapter one. " + "It was a dark and stormy night. " * 80
    assert quality_score(good) > 0.6
    assert not is_junk(good)
    assert is_junk("hi")                     # too short
    assert is_junk("%%%% " * 20)             # low quality


# --------------------------------------------------------------------------- #
# dedup
# --------------------------------------------------------------------------- #
def _para(seed: int) -> str:
    # seed-embedded words: different seeds share NO shingles (disjoint vocab),
    # identical seeds are exact duplicates — keeps group assertions unambiguous
    words = [f"s{seed}w{i}" for i in range(200)]
    return " ".join(words)


def test_identical_texts_grouped():
    a, b = _para(1), _para(1)
    groups = near_dup_groups([a, b, _para(2)], threshold=0.8)
    assert any(set(g) == {0, 1} for g in groups)


def test_unrelated_texts_not_grouped():
    groups = near_dup_groups([_para(1), _para(2), _para(3)], threshold=0.8)
    for g in groups:
        assert len(g) < 3


def test_minhash_jaccard_sanity():
    s1, s2 = shingle(_para(1)), shingle(_para(1))
    s3 = shingle(_para(5))
    same = jaccard_est(minhash_sig(s1), minhash_sig(s2))
    diff = jaccard_est(minhash_sig(s1), minhash_sig(s3))
    assert same > 0.95
    assert diff < 0.5


def test_dedup_deterministic():
    texts = [_para(1), _para(1), _para(2)]
    assert near_dup_groups(texts) == near_dup_groups(texts)


# --------------------------------------------------------------------------- #
# fertility
# --------------------------------------------------------------------------- #
def test_script_detection():
    assert detect_script("नमस्ते दुनिया यो एक परीक्षण पाठ हो") == "devanagari"
    assert detect_script("Hello wonderful world") == "latin"
    assert detect_script("你好世界 中国") == "cjk"
    assert detect_script("Привет мир") == "cyrillic"


def test_chars_per_token_and_tokens():
    t = "hello world this is fine"
    assert tokens_of(t) == ["hello", "world", "this", "is", "fine"]
    assert chars_per_token(t) == pytest.approx(len(t) / 5, abs=0.01)


def test_fertility_report_and_gate():
    en_docs = ["the quick brown fox jumps over the lazy dog " * 200]
    ne_docs = ["नमस्ते दुनिया यो एक परीक्षण पाठ हो " * 200]
    report = fertility_report({"en": en_docs, "ne": ne_docs})
    assert report["en"]["script"] == "latin"
    assert report["ne"]["script"] == "devanagari"
    assert report["en"]["tokens"] >= 1000
    # sane docs pass
    assert fertility_gate(report, max_cpt=12.0, min_tokens=1000) == []
    # empty language fails
    bad = fertility_report({"xx": ["   "]})
    problems = fertility_gate(bad, min_tokens=10)
    assert problems


def test_fertility_gate_flags_fragmenting_tokenizer():
    # simulate a pathological tokenizer: one token per char → huge cpt
    report = {"en": {"docs": 1, "chars": 5000, "tokens": 100,
                     "chars_per_token": 50.0, "script": "latin"}}
    problems = fertility_gate(report, max_cpt=6.0, min_tokens=50)
    assert any("fragment" in p for p in problems)


# --------------------------------------------------------------------------- #
# manifest
# --------------------------------------------------------------------------- #
def test_manifest_write_verify_roundtrip(tmp_path):
    shards = tmp_path / "shards"
    entries = [
        write_shard(shards, "shard-000",
                    [{"text": "hello world " * 50, "lang": "en"}],
                    source_id="gutenberg", license="public-domain"),
        write_shard(shards, "shard-001",
                    [{"text": "नमस्ते दुनिया " * 50, "lang": "ne"}],
                    source_id="wikipedia", license="CC-BY-SA-4.0"),
    ]
    m = tmp_path / "manifest.jsonl"
    append_manifest(m, entries)
    assert verify_manifest(m, shards) == []


def test_manifest_detects_tampering(tmp_path):
    shards = tmp_path / "shards"
    entry = write_shard(shards, "shard-000",
                        [{"text": "original text " * 50, "lang": "en"}],
                        source_id="gutenberg", license="public-domain")
    m = tmp_path / "manifest.jsonl"
    append_manifest(m, [entry])
    # tamper with the shard
    (shards / "shard-000.jsonl").write_text("evil\n")
    problems = verify_manifest(m, shards)
    assert any("sha256 mismatch" in p for p in problems)


def test_manifest_rejects_duplicate_shard_ids(tmp_path):
    shards = tmp_path / "shards"
    e = write_shard(shards, "dup", [{"text": "x" * 500, "lang": "en"}],
                    source_id="gutenberg", license="pd")
    m = tmp_path / "manifest.jsonl"
    append_manifest(m, [e])
    with pytest.raises(ValueError, match="duplicate"):
        append_manifest(m, [e])


def test_write_shard_requires_text_and_lang(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        write_shard(tmp_path, "bad", [{"text": "hi"}], source_id="x", license="y")
