"""Module cartridge contract validation."""

import pytest

from troc.config import ModelConfig
from troc.modules import ModuleSpec, load_module

ARCH = ModelConfig()


def _lora(**over):
    base = dict(
        id="troc.code",
        type="lora",
        version="1.0.0",
        base_compat="troc-m@ckpt-001",
        checksum="sha256:" + "ab" * 32,
        rank=32,
        target_layers=["attn.q", "attn.v", "ffn.gate", "ffn.up", "ffn.down"],
        data_licenses=["CC-BY-4.0"],
        activation_token="<|mod:03|>",
    )
    base.update(over)
    return ModuleSpec.from_dict(base)


def test_valid_lora_passes():
    assert _lora().validate(ARCH) == []


def test_prompt_module_minimal():
    spec = ModuleSpec.from_dict(
        dict(id="troc.prompt.writing", type="prompt", version="1.0.0",
             base_compat="troc-m@v1.0", data_licenses=["MIT"])
    )
    assert spec.validate(ARCH) == []


def test_lora_requires_checksum():
    errs = _lora(checksum="").validate(ARCH)
    assert any("checksum" in e for e in errs)


def test_lora_rank_bounds():
    assert any("rank" in e for e in _lora(rank=0).validate(ARCH))
    assert any("rank" in e for e in _lora(rank=65).validate(ARCH))


def test_target_layers_must_be_in_frozen_manifest():
    errs = _lora(target_layers=["ffn.nope", "attn.q"]).validate(ARCH)
    assert any("ffn.nope" in e for e in errs)


def test_base_compat_format():
    errs = _lora(base_compat="troc-m").validate(ARCH)
    assert any("base_compat" in e for e in errs)


def test_activation_token_must_be_reserved_range():
    assert any("reserved range" in e for e in _lora(activation_token="<|mod:99|>").validate(ARCH))
    assert any("activation_token" in e for e in _lora(activation_token="<|nope|>").validate(ARCH))


def test_unknown_field_rejected():
    with pytest.raises(ValueError, match="unknown"):
        ModuleSpec.from_dict(dict(id="a.b", type="prompt", version="1",
                                  base_compat="troc@v1", hack=True))


def test_missing_required_field():
    with pytest.raises(ValueError, match="missing"):
        ModuleSpec.from_dict(dict(id="a.b", type="prompt"))


def test_load_module_from_yaml(tmp_path):
    p = tmp_path / "module.yaml"
    p.write_text(
        "id: demo.lora\n"
        "type: lora\n"
        "version: '0.1.0'\n"
        "base_compat: troc-m@ckpt-001\n"
        "checksum: sha256:" + "cd" * 32 + "\n"
        "rank: 16\n"
        "target_layers: [attn.q, attn.o]\n"
        "data_licenses: [CC0-1.0]\n"
    )
    spec = load_module(p, ARCH)
    assert spec.rank == 16 and spec.type == "lora"


def test_load_module_rejects_invalid(tmp_path):
    p = tmp_path / "module.yaml"
    p.write_text("id: BAD ID\ntype: lora\nversion: '1'\nbase_compat: troc@v1\n")
    with pytest.raises(ValueError, match="invalid module"):
        load_module(p, ARCH)
