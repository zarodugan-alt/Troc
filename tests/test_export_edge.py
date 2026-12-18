"""Edge export pipeline (ONNX float + int8) — the phone deliverable."""

from __future__ import annotations

import json

import pytest


def _skip_unless_exportable():
    pytest.importorskip("torch", reason="torch not installed (spikes run it)")
    pytest.importorskip("onnx", reason="onnx not installed")
    pytest.importorskip("onnxscript", reason="onnxscript not installed")
    pytest.importorskip("onnxruntime", reason="onnxruntime not installed")


def test_export_edge_float_and_int8(tmp_path):
    """Float graph is numerically identical (≤5e-3), int8 agrees (≤2.0),
    meta sidecar written; any .onnx.data sidecar is listed in stats."""
    _skip_unless_exportable()
    from troc.export import export_edge
    from troc.model import TROCTiny, tiny_config

    cfg = tiny_config(vocab_size=600)
    cfg.validate()
    model = TROCTiny(cfg)
    stats = export_edge(model, cfg, tmp_path, seq=16, int8=True, check=True)

    assert stats["max_diff"] <= 5e-3, stats
    assert stats["int8_max_diff"] <= 2.0, stats
    for name in ("troc_edge.onnx", "troc_edge.int8.onnx", "edge_meta.json"):
        assert (tmp_path / name).is_file(), name
    sidecar = tmp_path / "troc_edge.onnx.data"
    if sidecar.exists():
        assert sidecar.name in stats["files"], stats["files"]
    meta = json.loads((tmp_path / "edge_meta.json").read_text())
    assert meta["config"]["vocab_size"] == 600
    assert meta["stats"]["params"] == stats["params"]


def test_export_rejects_moe():
    _skip_unless_exportable()
    from troc.export import export_edge
    from troc.model import TROCTiny, tiny_config

    cfg = tiny_config(vocab_size=600, moe_enabled=True)
    model = TROCTiny(cfg)
    with pytest.raises(RuntimeError, match="MoE"):
        export_edge(model, cfg, "/tmp/should_not_exist_edge", seq=8,
                    int8=False, check=False)


def test_load_from_ckpt_roundtrip(tmp_path):
    """Trainer checkpoint (state.pt + meta) → model with identical weights."""
    torch = pytest.importorskip("torch", reason="torch not installed")
    from troc.checkpoint import CheckpointMeta, save_checkpoint
    from troc.export import load_from_ckpt
    from troc.model import TROCTiny, tiny_config

    cfg = tiny_config(vocab_size=600)
    cfg.validate()
    src = TROCTiny(cfg)
    ckpt = tmp_path / "ckpt-000000010"
    save_checkpoint(ckpt, CheckpointMeta(
        step=10, tokens_seen=40960, config_hash=cfg.compute_hash(),
        git_sha="test", backend="cpu", loss=5.0),
        state={"model": src.state_dict(), "opt": {}, "config": cfg.to_dict()})

    loaded, lcfg = load_from_ckpt(ckpt)
    assert lcfg.to_dict() == cfg.to_dict()
    a = src.state_dict()
    b = loaded.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
