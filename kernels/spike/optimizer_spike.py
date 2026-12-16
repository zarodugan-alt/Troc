#!/usr/bin/env python3
"""Phase-0 optimizer spike: AdamW vs Adafactor vs Muon on a synthetic task.

Why: the 2026 literature reports Muon × MLA structural misalignment — any
optimizer choice must be measured on OUR stack before Phase 2 scale-up
(ARCH §6, §13-A4). Also measures whether optimizer states fit in memory at
reference scale (13-D: the 2.2B × Adam ≈ 26GB trap).

Run on Kaggle (GPU or CPU). Writes optimizer_spike.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from troc.model import TROCTiny, tiny_config

OUT = Path("/kaggle/working/optimizer_spike.json") if Path("/kaggle").exists() else Path("optimizer_spike.json")
STEPS = 40


# --------------------------------------------------------------------------- #
# optimizers under test
# --------------------------------------------------------------------------- #
class Adafactor(nn.Module):
    """Minimal factored-Adam alternative (row/col second moments)."""

    def __init__(self, params, lr=3e-3, beta2=0.999, eps=1e-30):
        super().__init__()
        self.params = list(params)
        self.lr, self.beta2, self.eps = lr, beta2, eps
        self.state = {}

    @torch.no_grad()
    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            st = self.state.setdefault(p, {})
            g = p.grad
            if p.dim() >= 2:
                vr = st.setdefault("vr", torch.zeros(p.shape[0], 1, device=p.device))
                vc = st.setdefault("vc", torch.zeros(1, p.shape[1], device=p.device))
                g2 = g * g
                # row variance = mean over columns; col variance = mean over rows
                vr.mul_(self.beta2).add_(g2.mean(dim=1, keepdim=True) * (1 - self.beta2))
                vc.mul_(self.beta2).add_(g2.mean(dim=0, keepdim=True) * (1 - self.beta2))
                r = torch.rsqrt(vr / (vr.mean() + self.eps) + self.eps)
                c = torch.rsqrt(vc / (vc.mean() + self.eps) + self.eps)
                p.add_(-self.lr * g * r * c)
            else:
                v = st.setdefault("v", torch.zeros_like(p))
                v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
                p.add_(-self.lr * g / (v.sqrt() + self.eps))


def _newton_schulz(A: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate orthogonalization (Muon's core).

    Operates on the tall orientation: for (m, n) with m >= n iterate
    X ← 1.5·X − 0.5·(X Xᵀ)·X, which stays (m, n). Transposes are handled
    so both up-projections and down-projections work.
    """
    X = A / (A.norm() + 1e-7)
    transposed = False
    if X.shape[0] < X.shape[1]:
        X = X.mT
        transposed = True
    for _ in range(steps):
        T = X @ X.mT                       # (m, m)
        X = 1.5 * X - 0.5 * (T @ X)
    return X.mT if transposed else X


class Muon(nn.Module):
    """Muon for 2D params (momentum + orthogonalized step); AdamW elsewhere."""

    def __init__(self, params, lr=3e-3, momentum=0.95):
        super().__init__()
        self.matrix, self.scalar = [], []
        for p in params:
            (self.matrix if p.dim() >= 2 else self.scalar).append(p)
        self.lr, self.momentum = lr, momentum
        self.mom = {p: torch.zeros_like(p) for p in self.matrix}
        self.adam = torch.optim.AdamW(self.scalar, lr=lr)

    @torch.no_grad()
    def step(self):
        for p in self.matrix:
            g = p.grad
            if g is None:
                continue
            m = self.mom.get(p)
            if m is None or m.device != p.device:
                m = torch.zeros_like(p)
                self.mom[p] = m
            m.mul_(self.momentum).add_(g)
            g_hat = m.clone()
            if p.dim() >= 2 and min(p.shape) > 4:
                g_hat = _newton_schulz(g_hat)
            scale = max(1.0, p.numel() ** 0.5 / max(*p.shape) ** 0.5) ** 0.5
            p.add_(-self.lr * scale * g_hat)
        self.adam.step()

    def zero_grad(self, set_to_none: bool = True):
        for p in self.matrix + self.scalar:
            p.grad = None


def _synthetic_batch(cfg, b=8, t=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(512, cfg.vocab_size, (b, t), generator=g)
    return x, x.clone()


def run(name: str, make_opt, cfg) -> dict:
    torch.manual_seed(0)
    model = TROCTiny(cfg)
    x, y = _synthetic_batch(cfg)
    if torch.cuda.is_available():
        model, x, y = model.cuda(), x.cuda(), y.cuda()
    # build the optimizer AFTER the device move: Muon pre-allocates momentum
    # buffers with zeros_like(p) and they must live on the same device
    opt = make_opt(model.parameters())

    for _ in range(3):  # warmup
        loss = model(x, targets=y)["loss"]
        loss.backward()
        opt.zero_grad(set_to_none=True) if not isinstance(opt, Muon) else opt.zero_grad()

    t0 = time.time()
    last = math.inf
    peak0 = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    for _ in range(STEPS):
        loss = model(x, targets=y)["loss"]
        if isinstance(opt, Muon):
            opt.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    return {
        "optimizer": name,
        "steps": STEPS,
        "seconds": round(dt, 3),
        "final_loss": round(last, 4),
        "peak_vram_bytes": peak,
        "vram_mb": round(peak / 1e6, 1),
    }


def main() -> None:
    cfg = tiny_config(d_model=256, n_layers=6, d_ff=512, vocab_size=1024 + 512,
                      n_heads=8)
    results = []
    results.append(run("adamw", lambda p: torch.optim.AdamW(p, lr=3e-4), cfg))
    results.append(run("adafactor", lambda p: Adafactor(p, lr=3e-3), cfg))
    results.append(run("muon", lambda p: Muon(p, lr=3e-3), cfg))
    out = {"torch": torch.__version__,
           "cuda": torch.cuda.is_available(),
           "config": cfg.to_dict(), "results": results}
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
