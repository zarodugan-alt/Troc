"""Edge export: TROC dense checkpoints → ONNX (float32 + int8) for phones.

Why: the ARCH envelope (TROC-M int4 ≈ 1.0–1.1 GB) exists so the model fits
an 8 GB phone; this module produces the actual artifact. v1 scope:

  * dense configs only (TROC-S; MoE routing needs an ORT-friendly rewrite),
  * fixed-shape full-sequence graph (prefill + recompute decode) — proves
    the pipeline and ships a phone-runnable model; incremental KV decode
    (per-token graphs) is the follow-up for generation speed on weak CPUs,
  * float32 = numerical reference, int8 (onnxruntime.quantization) = the
    phone artifact (~1/4 the size, CPU-friendly).

The exported logits cover the full vocab including the RESERVED rows: the
phone side maps ids with the RESERVED offset and decodes with the corpus
`tokenizer.model` (ship it next to the .onnx).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

# --------------------------------------------------------------------------- #
# wrapper
# --------------------------------------------------------------------------- #


class _LogitsOnly(nn.Module):
    """input_ids (B, T) int64 → logits (B, T, V) float32. cond/targets dropped."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)["logits"]


def wrap(model: nn.Module) -> _LogitsOnly:
    m = _LogitsOnly(model)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# --------------------------------------------------------------------------- #
# checkpoint → model
# --------------------------------------------------------------------------- #


def load_from_ckpt(ckpt_dir: str | Path) -> tuple[nn.Module, Any]:
    """Build the model from a trainer checkpoint dir (state.pt + config)."""
    from troc.checkpoint import load_state
    from troc.config import ModelConfig

    state = load_state(ckpt_dir, map_location="cpu")
    if not isinstance(state, dict) or "config" not in state:
        raise RuntimeError(f"no usable config in {ckpt_dir}/state.pt")
    cfg = ModelConfig.from_dict(state["config"])
    cfg.validate()
    from troc.model import TROCTiny

    model = TROCTiny(cfg)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, cfg


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #


def _parity(wrapper: nn.Module, onnx_path: Path, seq: int, batch: int,
            vocab: int, atol: float) -> float:
    """Max |torch − onnxruntime| on random inputs (float32 graphs)."""
    import numpy as np
    import onnxruntime as ort

    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, vocab, (batch, seq), generator=g)
    with torch.no_grad():
        ref = wrapper(ids).float().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"input_ids": ids.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    if diff > atol:
        raise RuntimeError(f"parity failed for {onnx_path.name}: "
                         f"max|Δ|={diff:.2e} > atol={atol:.0e}")
    return diff


def export_edge(
    model: nn.Module,
    cfg: Any,
    out_dir: str | Path,
    seq: int = 2048,
    batch: int = 1,
    int8: bool = True,
    check: bool = True,
    opset: int = 18,
) -> dict[str, Any]:
    # opset 18: torch emits18 natively — asking for 17 triggers an ONNX
    # version-conversion attempt that (a) fails on dynamic-axes ops and
    # (b) doubles peak RAM (full proto string), which OOMs small boxes.
    """Export `model` → out_dir/{troc_edge.onnx, troc_edge.int8.onnx}.

    Returns a stats dict (printed by the trainer as EDGE_JSON). `check=True`
    verifies float parity against onnxruntime (requires onnxruntime; the
    int8 step needs onnx+onnxruntime — installed on demand when missing).
    """
    if getattr(cfg, "moe_enabled", False):
        raise RuntimeError("MoE export not supported yet (dense TROC-S only)")

    # dynamo exporter needs onnxscript; parity/quantize need onnx+onnxruntime
    # (kernel sessions don't ship them — install on demand, internet is on).
    try:
        import onnx  # noqa: F401
        import onnxscript  # noqa: F401
        import onnxruntime as ort  # noqa: F401
    except ImportError:
        import subprocess
        import sys
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q",
             "onnx", "onnxscript", "onnxruntime"],
            capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"edge export deps unavailable: {r.stderr[-200:]}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # export from CPU: avoids GPU→CPU initializer copies mid-export (session
    # end no longer needs the model on device — metrics/GEN already ran).
    wrapper = wrap(model).to("cpu")
    vocab = cfg.vocab_size
    t0 = time.time()

    float_path = out / "troc_edge.onnx"
    ids = torch.zeros((batch, seq), dtype=torch.long)
    torch.onnx.export(
        wrapper,
        (ids,),
        str(float_path),
        input_names=["input_ids"],
        output_names=["logits"],
        opset_version=opset,
        dynamo=True,
    )
    t_export = time.time() - t0

    stats: dict[str, Any] = {
        "seq": seq, "batch": batch, "vocab": vocab,
        "params": sum(p.numel() for p in model.parameters()),
        "files": [float_path.name],
        "bytes": {float_path.name: float_path.stat().st_size},
        "export_s": round(t_export, 1),
        "opset": opset,
    }
    # dynamo shards big initializers into a .onnx.data sidecar — keep the
    # PAIR (inlining re-serializes the whole proto and doubles peak RAM;
    # the phone ships the self-contained int8 file anyway).
    sidecar = Path(str(float_path) + ".data")
    if sidecar.exists():
        stats["files"].append(sidecar.name)
        stats["bytes"][sidecar.name] = sidecar.stat().st_size

    if check:
        stats["max_diff"] = round(_parity(wrapper, float_path, seq, batch,
                                          vocab, atol=5e-3), 6)

    if int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out / "troc_edge.int8.onnx"
        quantize_dynamic(str(float_path), str(int8_path),
                         weight_type=QuantType.QInt8)
        stats["files"].append(int8_path.name)
        stats["bytes"][int8_path.name] = int8_path.stat().st_size
        if check:
            # quantization moves logits: assert agreement, not identity
            stats["int8_max_diff"] = round(
                _parity(wrapper, int8_path, seq, batch, vocab, atol=2.0), 4)

    # sidecar: config + provenance for the phone app
    (out / "edge_meta.json").write_text(json.dumps(
        {"config": cfg.to_dict(), "stats": stats}, indent=2, sort_keys=True))
    stats["files"].append("edge_meta.json")
    stats["wall_s"] = round(time.time() - t0, 1)
    return stats
