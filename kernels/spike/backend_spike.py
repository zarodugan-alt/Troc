#!/usr/bin/env python3
"""Phase-0 backend spike: T4 vs TPU vs CPU throughput for the reference model.

Answers: which backend trains fastest, and does the TPU path (torch_xla) even
work? Record results in docs/ROADMAP.md before Phase 2.

Run on Kaggle (GPU session), then again on a TPU session.
Writes spike_metrics.json to /kaggle/working.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from troc.model import TROCTiny, tiny_config

SEQ, BATCH, STEPS = 512, 8, 10
OUT = Path("/kaggle/working/spike_metrics.json") if Path("/kaggle").exists() else Path("spike_metrics.json")


def device_info() -> dict:
    if torch.cuda.is_available():
        return {
            "kind": f"cuda-x{torch.cuda.device_count()}",
            "name": torch.cuda.get_device_name(0),
            "bf16": torch.cuda.is_bf16_supported(),
        }
    try:  # torch_xla
        import torch_xla.core.xla_model as xm

        return {"kind": "tpu", "name": str(xm.xla_device()), "bf16": True}
    except Exception:
        return {"kind": "cpu", "name": "cpu", "bf16": False}


def main() -> None:
    torch.manual_seed(0)
    dev = device_info()
    use_amp, amp_dtype = False, None
    if dev["kind"].startswith("cuda"):
        use_amp, amp_dtype = True, (torch.bfloat16 if dev["bf16"] else torch.float16)
    elif dev["kind"] == "tpu":
        use_amp, amp_dtype = True, torch.bfloat16

    cfg = tiny_config(moe_enabled=True, n_experts=8, top_k=2,
                      expert_d_ff=128, shared_d_ff=256, d_model=256, n_layers=6,
                      n_heads=8)
    model = TROCTiny(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    x = torch.randint(512, cfg.vocab_size, (BATCH, SEQ))
    if dev["kind"].startswith("cuda"):
        model, x = model.cuda(), x.cuda()
    elif dev["kind"] == "tpu":
        import torch_xla.core.xla_model as xm

        device = xm.xla_device()
        model, x = model.to(device), x.to(device)

    # warmup (compilation, autotune)
    for _ in range(2):
        loss = model(x, targets=x)["loss"]
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    if dev["kind"].startswith("cuda"):
        torch.cuda.synchronize()
    elif dev["kind"] == "tpu":
        import torch_xla.core.xla_model as xm

        xm.mark_step()

    t0 = time.time()
    last_loss = 0.0
    for _ in range(STEPS):
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp and dev["kind"] == "cuda"):
            loss = model(x, targets=x)["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last_loss = float(loss)
    if dev["kind"].startswith("cuda"):
        torch.cuda.synchronize()
    elif dev["kind"] == "tpu":
        import torch_xla.core.xla_model as xm

        xm.mark_step()
    dt = time.time() - t0

    tokens = STEPS * BATCH * SEQ
    metrics = {
        "device": dev,
        "config": cfg.to_dict(),
        "steps": STEPS,
        "seconds": round(dt, 3),
        "tokens_per_s": round(tokens / dt, 1),
        "final_loss": round(last_loss, 4),
        "torch": torch.__version__,
    }
    OUT.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
