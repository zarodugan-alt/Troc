"""Reference TROC-1 model — dense-first, module-ready.

This is the *specification implementation* used by Phase-0 spikes and unit
tests; the production training kernel will grow from it (flash/xformers
kernels, packing, MTP heads, MLA-lite global layers are Phase 1+ swaps behind
the same interfaces).

Module-readiness hooks present today (ARCH §10):
  * MoE router accepts a conditioning vector `c` (default zero): logits += W_c @ c
  * adapter hook linears are standard nn.Linear named attn.{q,k,v,o}/ffn.*
  * untied lm_head, RMSNorm, reserved-embedding rows for vocab < RESERVED
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, RESERVED


# --------------------------------------------------------------------------- #
# basics
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).type_as(x) * self.weight


def build_rope(head_dim: int, fraction: float, theta: float, seq: int, device, dtype,
               scaling: str = "none", scale: float = 1.0):
    """Precompute cos/sin for the first `fraction * head_dim` dims.

    `scaling="yarn"` with `scale > 1` applies NTK-by-parts interpolation
    (YaRN): low frequencies (long wavelengths) are divided by `scale` so the
    position range extends by `scale`, mid frequencies blend smoothly, high
    frequencies are untouched — continuous at both band edges. `scale=1`
    is exactly the `none` path (asserted by tests).
    """
    rot_dim = int(head_dim * fraction)
    if rot_dim % 2:
        rot_dim -= 1
    inv = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=device).float() / rot_dim))
    if scaling == "yarn" and scale > 1.0:
        # u = dim / wavelength; bands: u <= 1/beta_fast (long λ, scale it),
        # u >= 1/beta_slow = 1 (short λ, keep), smooth blend in between.
        beta_fast, beta_slow = 32.0, 1.0
        u = inv * rot_dim / (2.0 * math.pi)
        lo, hi = 1.0 / beta_fast, 1.0 / beta_slow
        smooth = ((u - lo) / (hi - lo)).clamp(0.0, 1.0)
        inv = smooth * inv + (1.0 - smooth) * inv / scale
    t = torch.arange(seq, device=device).float()
    freqs = torch.outer(t, inv)                      # (seq, rot_dim/2)
    return torch.cos(freqs), torch.sin(freqs), rot_dim


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int) -> torch.Tensor:
    # x: (B, H, T, D); cos/sin: (T, rot_dim/2) — rotate-half over the first
    # rot_dim dims, everything past rot_dim passes through untouched.
    if rot_dim <= 0:
        return x
    half = rot_dim // 2
    x1, x2 = x[..., :half], x[..., half:rot_dim]
    tail = x[..., rot_dim:]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2, tail], dim=-1)


# --------------------------------------------------------------------------- #
# attention (GQA + optional sliding window + QK-norm + logit soft-cap)
# --------------------------------------------------------------------------- #
class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, H, KV, D = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.H, self.KV, self.D = H, KV, D
        self.q = nn.Linear(d, H * D, bias=False)
        self.k = nn.Linear(d, KV * D, bias=False)
        self.v = nn.Linear(d, KV * D, bias=False)
        self.o = nn.Linear(H * D, d, bias=False)
        self.q_norm = RMSNorm(D) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(D) if cfg.qk_norm else nn.Identity()
        self.drop = nn.Dropout(cfg.dropout)
        # YaRN attention-temperature correction (§3): neutral at scale=1
        self._mscale = 1.0
        if cfg.rope_scaling == "yarn" and cfg.rope_scale > 1.0:
            self._mscale = math.sqrt(1.0 + 0.1 * math.log(cfg.rope_scale))
        # zero-init output projection: residual stream starts as identity-ish
        nn.init.zeros_(self.o.weight)

    def forward(self, x: torch.Tensor, window: int, cos, sin, rot_dim: int,
                cache=None) -> torch.Tensor:
        """cache=None → full pass (training/prefill); an AttnCache (backbone)
        → append current K/V and score against the cached window (decode)."""
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.H, self.D).transpose(1, 2)
        k = self.k(x).view(B, T, self.KV, self.D).transpose(1, 2)
        v = self.v(x).view(B, T, self.KV, self.D).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        if rot_dim > 0:
            q = apply_rope(q, cos, sin, rot_dim)
            k = apply_rope(k, cos, sin, rot_dim)

        if cache is not None:
            return self.o(self._score_cached(x, q, k, v, window, cache))

        if self.KV != self.H:                       # GQA: repeat kv heads
            rep = self.H // self.KV
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.D)
        if self._mscale != 1.0:
            scores = scores * self._mscale

        # causal + optional sliding window mask
        idx = torch.arange(T, device=x.device)
        causal = idx[:, None] - idx[None, :]        # q_idx - k_idx >= 0 → allowed
        mask = causal >= 0
        if window > 0:
            mask = mask & (causal <= window)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))

        if self.cfg.logit_softcap > 0:
            cap = self.cfg.logit_softcap
            scores = cap * torch.tanh(scores / cap)

        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v)                 # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, self.H * self.D)
        return self.o(out)

    def _score_cached(self, x, q, k, v, window, cache):
        """Decode path: append (KV-head, RoPE'd) K/V, score the new queries
        against the stored window with an explicit position-distance mask."""
        B, T, _ = x.shape
        n0 = cache.n                                # absolute position of x[:, 0]
        cache.append(k, v)                          # may trim to window+1
        n = cache.n
        K, V = cache.k, cache.v                     # (B, KV, N, D)
        N = K.shape[2]
        if self.KV != self.H:
            rep = self.H // self.KV
            K = K.repeat_interleave(rep, dim=1)
            V = V.repeat_interleave(rep, dim=1)

        scores = torch.matmul(q, K.transpose(-2, -1)) / math.sqrt(self.D)
        if self._mscale != 1.0:
            scores = scores * self._mscale
        cur = n0 + torch.arange(T, device=x.device)
        stored = torch.arange(n - N, n, device=x.device)
        dist = cur[:, None] - stored[None, :]
        mask = dist >= 0
        if window > 0:
            mask = mask & (dist <= window)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        if self.cfg.logit_softcap > 0:
            cap = self.cfg.logit_softcap
            scores = cap * torch.tanh(scores / cap)
        attn = F.softmax(scores.float(), dim=-1).to(V.dtype)
        attn = self.drop(attn)
        out = torch.matmul(attn, V)
        return out.transpose(1, 2).contiguous().view(B, T, self.H * self.D)


# --------------------------------------------------------------------------- #
# FFN variants
# --------------------------------------------------------------------------- #
class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d, d_ff, bias=False)
        self.up = nn.Linear(d, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoEFFN(nn.Module):
    """Fine-grained experts + shared expert, top-k, aux-free router bias,
    and the module-conditioning input (c=0 → plain routing)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.router = nn.Linear(d, cfg.n_experts, bias=False)
        self.cond_proj = nn.Linear(cfg.cond_dim, cfg.n_experts, bias=False)
        # conditioning starts inert: weight zeroed → c has no effect until
        # a future module/phase trains it (keeps base v1.0 behavior pure)
        nn.init.zeros_(self.cond_proj.weight)
        self.shared = SwiGLU(d, cfg.shared_d_ff)
        self.experts = nn.ModuleList([SwiGLU(d, cfg.expert_d_ff) for _ in range(cfg.n_experts)])
        # aux-free balancing bias (DeepSeek-V3 style): per-expert scalar
        self.router_bias = nn.Parameter(torch.zeros(cfg.n_experts))
        self.z_w = cfg.router_z_loss_w

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        B, T, d = x.shape
        h = x.reshape(-1, d)                                    # (N, d)
        logits = self.router(h)                                 # (N, E)
        if cond is not None:
            # cond: (B, cond_dim) → broadcast per-token router bias (§10.3)
            bias = self.cond_proj(cond)                         # (B, E)
            logits = logits + bias.unsqueeze(1).expand(-1, T, -1).reshape(-1, self.cfg.n_experts)
        logits = logits + self.router_bias

        topk = min(self.cfg.top_k, self.cfg.n_experts)
        scores, idx = torch.topk(logits, topk, dim=-1)
        weights = F.softmax(scores, dim=-1)

        out = self.shared(h)
        # gather per-expert outputs (small-scale: simple loop over top-k slots)
        acc = torch.zeros_like(h)
        for j in range(topk):
            e = idx[:, j]                                       # (N,)
            w = weights[:, j]
            # route tokens per expert via mask (fine at our scale/spike scale)
            for expert_id in torch.unique(e):
                sel = e == expert_id
                if sel.any():
                    acc[sel] += w[sel, None] * self.experts[expert_id](h[sel])
        out = out + acc

        if self.training:
            # router z-loss (stability); added to the total loss by the model
            self._last_z = torch.logsumexp(logits, dim=-1).pow(2).mean()
        return out.view(B, T, d)

    def z_loss(self) -> torch.Tensor:
        return getattr(self, "_last_z", torch.tensor(0.0))


# --------------------------------------------------------------------------- #
# block + backbone
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, idx: int):
        super().__init__()
        self.cfg = cfg
        self.idx = idx
        self.window = cfg.layer_window(idx)      # 0 = global (full causal)
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = MoEFFN(cfg) if cfg.moe_enabled else SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x, cos, sin, rot_dim, cond):
        x = x + self.attn(self.norm1(x), self.window, cos, sin, rot_dim)
        if isinstance(self.ffn, MoEFFN):
            x = x + self.ffn(self.norm2(x), cond)
        else:
            x = x + self.ffn(self.norm2(x))
        return x


class TROCTiny(nn.Module):
    """Reference backbone. `cond` is the module-conditioning vector (§10.3)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # untied
        self.drop = nn.Dropout(cfg.dropout)
        # gradient checkpointing (Phase 2): recompute blocks in backward to
        # fit TROC-S on a single 16GB T4. NOTE: safe for dense configs; MoE
        # training needs the router z-loss exposed outside the checkpointed
        # region (handled when MoE training goes live).
        self.grad_checkpoint = False
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            if m.weight.requires_grad and m.weight.abs().sum() > 0:
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,               # (B, T)
        cond: torch.Tensor | None = None,      # (B, cond_dim) module conditioning
        targets: torch.Tensor | None = None,   # (B, T)
    ) -> dict[str, Any]:
        B, T = input_ids.shape
        x = self.drop(self.embed(input_ids))
        cos, sin, rot_dim = build_rope(
            self.cfg.head_dim, self.cfg.rope_fraction, self.cfg.rope_theta,
            T, input_ids.device, x.dtype,
        )
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                from torch.utils.checkpoint import checkpoint

                x = checkpoint(blk, x, cos, sin, rot_dim, cond,
                               use_reentrant=False)
            else:
                x = blk(x, cos, sin, rot_dim, cond)
        x = self.final_norm(x)
        logits = self.lm_head(x)                # (B, T, V)

        out: dict[str, Any] = {"logits": logits}
        if targets is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                targets[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            if self.cfg.moe_enabled and self.training:
                z = sum(
                    getattr(b.ffn, "_last_z", torch.zeros((), device=logits.device))
                    for b in self.blocks
                    if isinstance(b.ffn, MoEFFN)
                )
                out["z_loss"] = z
                loss = loss + self.cfg.router_z_loss_w * z
            out["loss"] = loss
        return out

    # ------------------------------------------------------------------ #
    def num_params(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def set_module_conditioning_enabled(self, enabled: bool) -> None:
        """Future modules train cond_proj; base v1.0 keeps it frozen at zero."""
        for p in self.parameters():
            if p is None:
                continue
        for blk in self.blocks:
            if isinstance(blk.ffn, MoEFFN):
                blk.ffn.cond_proj.weight.requires_grad_(enabled)


def troc_s_config(vocab_size: int | None = None, **overrides) -> ModelConfig:
    """TROC-S dense baseline — Phase 2 first real model (ARCH §4 tiers).

    ~293M params at vocab≈32k+RESERVED: 18 layers × (4·d² + 3·d·d_ff) with
    5:1 local:global (global_every=6 → globals at idx 5, 11, 17), GQA 16/4,
    head_dim 64, sliding window 1024, soft-cap 20. Sized to train on a
    single T4 (16 GB) at SEQ=2049-ish batches with bf16 autocast.
    """
    base = dict(
        name="troc-s",
        d_model=1024,
        n_layers=18,
        n_heads=16,
        n_kv_heads=4,
        head_dim=64,
        d_ff=2730,
        window=1024,
        global_every=6,
        rope_fraction=0.5,
        vocab_size=vocab_size if vocab_size is not None else RESERVED + 32000,
        cond_dim=64,
        logit_softcap=20.0,
    )
    base.update(overrides)
    cfg = ModelConfig(**base)
    cfg.validate()
    return cfg


def tiny_config(**overrides) -> ModelConfig:
    """Small config for spikes/tests (CPU-friendly)."""
    base = dict(
        name="troc-tiny",
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        d_ff=256,
        window=64,
        global_every=2,
        vocab_size=RESERVED + 512,
        cond_dim=16,
        logit_softcap=0.0,
    )
    base.update(overrides)
    cfg = ModelConfig(**base)
    cfg.validate()
    return cfg
