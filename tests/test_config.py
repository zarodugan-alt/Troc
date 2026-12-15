"""Config schema + frozen reserved-vocab layout."""

import pytest

from troc.config import (
    ADAPTER_API,
    ARCH_VERSION,
    CORE_SPECIALS,
    CORE_SPECIALS_START,
    LANG_COUNT,
    LANG_START,
    MOD_COUNT,
    MOD_START,
    RESERVED,
    ModelConfig,
    is_reserved_id,
    lang_token,
    mod_token,
    reserved_layout,
)


def test_defaults_valid():
    cfg = ModelConfig()
    cfg.validate()
    assert cfg.arch_version == ARCH_VERSION
    assert cfg.adapter_api == ADAPTER_API
    assert cfg.tie_embeddings is False


def test_reserved_layout_is_golden():
    """The layout is frozen at Base v1.0 — any drift breaks every module."""
    layout = reserved_layout()
    assert layout["pad"] == 0 and layout["eos"] == 1 and layout["bos"] == 2
    assert layout["core_specials"] == (3, 15)
    assert layout["mod"] == (16, 79)
    assert layout["lang"] == (80, 335)
    assert layout["reserved"] == 512
    assert CORE_SPECIALS_START == 3
    assert MOD_START + MOD_COUNT == LANG_START
    assert LANG_START + LANG_COUNT <= RESERVED
    assert len(CORE_SPECIALS) == 13


def test_token_helpers():
    assert mod_token(0) == "<|mod:00|>"
    assert mod_token(63) == "<|mod:63|>"
    assert lang_token(7) == "<|lang:007|>"
    with pytest.raises(ValueError):
        mod_token(64)
    with pytest.raises(ValueError):
        lang_token(256)


def test_is_reserved_id():
    assert is_reserved_id(0) and is_reserved_id(511)
    assert not is_reserved_id(512)


def test_validation_catches_width_mismatch():
    cfg = ModelConfig(d_model=100, n_heads=4, head_dim=32)
    with pytest.raises(ValueError, match="d_model"):
        cfg.validate()


def test_validation_catches_tie():
    cfg = ModelConfig(tie_embeddings=True)
    with pytest.raises(ValueError, match="tie_embeddings"):
        cfg.validate()


def test_moe_validation():
    cfg = ModelConfig(moe_enabled=True, n_experts=4, top_k=9)
    with pytest.raises(ValueError, match="top_k"):
        cfg.validate()


def test_json_roundtrip_and_hash():
    cfg = ModelConfig(name="troc-s", n_layers=8, d_model=512, n_heads=8, head_dim=64)
    cfg2 = ModelConfig.from_json(cfg.to_json())
    assert cfg2 == cfg
    h1, h2 = cfg.compute_hash(), cfg2.compute_hash()
    assert h1 == h2 and len(h1) == 16
    # provenance excluded from hash
    cfg3 = cfg.with_provenance(git_sha="abc123")
    assert cfg3.config_hash == h1
    assert cfg3.git_sha == "abc123"


def test_layer_pattern_5_to_1_style():
    cfg = ModelConfig(n_layers=12, global_every=6, window=4096)
    cfg.validate()
    globals_ = [i for i in range(12) if cfg.is_global_layer(i)]
    assert globals_ == [5, 11]                 # (idx+1) % 6 == 0
    assert cfg.layer_window(0) == 4096
    assert cfg.layer_window(5) == 0            # 0 = full causal


def test_adapter_manifest_frozen_targets():
    m = ModelConfig().adapter_manifest()
    assert m["adapter_api"] == ADAPTER_API
    assert set(m["targets"]) == {
        "attn.q", "attn.k", "attn.v", "attn.o",
        "ffn.gate", "ffn.up", "ffn.down",
    }
    assert m["max_rank"] == 64
