"""TROC-1 backbone — the full model specified in docs/ARCHITECTURE.md §3.

`TROC1` is the real architecture; `TROCTiny` in `troc.model` remains the
Phase-0 spike reference (kept byte-compatible: a dense, MTP-off `TROC1`
inits and computes exactly like `TROCTiny` for the same seed).

Implemented here, one-for-one with the binding spec:

  * 5 local sliding-window : 1 global layer interleave (Gemma-style §3)
  * MLA-lite latent KV on global layers: compressed KV latent + decoupled
    RoPE key + QK-norm (cache ≈ mla_latent_dim + rope_dim dims/token/layer)
  * chunk-summary sparse attention on MLA layers: queries attend their
    window over real tokens PLUS mean-pooled summaries of all *earlier*
    chunks — causally safe (own-chunk summaries are never visible)
  * 1 shared chunk indexer per `indexer_every` global layers (IndexShare)
  * fine-grained MoE FFN + shared expert, top-k, **fp32 router**, router
    z-loss, and a real DeepSeek-V3-style **aux-free EMA router bias** (a
    ruled update on selection frequency — not a learned parameter)
  * stable onion-ring expert groups 0=general/1=language/2=domain (§10.7)
  * module conditioning `logits += W_cond @ c`, c=0 by default (§10.3)
  * partial RoPE + YaRN staged extension (rope_scaling="yarn", rope_scale)
  * MTP next-k heads (1–2 lightweight heads → training signal + draft)
  * reserved-vocab embeddings, untied lm_head, adapter-hook linears named
    attn.{q,k,v,o} / ffn.{gate,up,down} (§10.2)

Forward contract (same as TROCTiny — the convention the spikes/tests use):
`model(ids, targets=ids)` — targets are the SAME ids; the next-token shift
happens inside the loss. z-loss / MTP loss are returned as separate keys
and folded into `loss` only while training.

Gradient-checkpointing note: the MoE z-loss is returned from the block (an
output of the checkpointed function), not stashed as a side effect, so its
gradient survives recomputation. The router-bias EMA update is applied once
per `TROC1.forward` *before* routing (from the previous step's stats), so
checkpoint recompute can never double-apply it or desync routing.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, RESERVED, derive_expert_groups
from .model import Attention, RMSNorm, SwiGLU, apply_rope, build_rope


def _rope_dim(cfg: ModelConfig) -> int:
    """Rotary dims actually used (mirrors build_rope's even adjustment)."""
    rd = int(cfg.head_dim * cfg.rope_fraction)
    return rd - (rd % 2)


# --------------------------------------------------------------------------- #
# chunk indexer (IndexShare-style: one shared per indexer_every global layers)
# --------------------------------------------------------------------------- #
class ChunkIndexer(nn.Module):
    """Mean-pooled chunk → summary latent for MLA sparse extension."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = max(cfg.d_model // 2, cfg.mla_latent_dim)
        self.fc1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, cfg.mla_latent_dim, bias=False)
        self.act = nn.SiLU()

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(pooled)))


# --------------------------------------------------------------------------- #
# decode cache (TROC1.generate)
# --------------------------------------------------------------------------- #
class AttnCache:
    """Per-layer KV cache for incremental decode.

    plain layers store GQA (k, v) — already RoPE'd at insert — trimmed to
    the last `window+1` positions (window=0 → everything). MLA layers store
    the computed nope keys, rotated decoupled-rope keys and values for the
    window, plus per-chunk accumulators (sums of normed hidden states and
    rotated rope keys) so chunk summaries are materialized exactly once,
    only for chunks strictly before the query's chunk — same causality rule
    as the batched forward.
    """

    def __init__(self, kind: str, window: int):
        self.kind = kind                     # "plain" | "mla"
        self.window = window                 # 0 = keep everything
        self.n = 0                           # absolute tokens appended
        self.k: torch.Tensor | None = None   # plain: (B,KV,T,D) · mla: nope
        self.v: torch.Tensor | None = None
        self.rope_k: torch.Tensor | None = None   # mla only: (B,T,rd)
        if kind == "mla":
            self.h_sum: dict[int, torch.Tensor] = {}
            self.rope_sum: dict[int, torch.Tensor] = {}
            self.counts: dict[int, int] = {}
            self.summaries: dict[int, tuple[torch.Tensor, ...]] = {}

    @property
    def cap(self) -> int | None:
        return None if self.window == 0 else self.window + 1

    def append(self, k: torch.Tensor, v: torch.Tensor,
               rope_k: torch.Tensor | None = None) -> None:
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)
        if rope_k is not None:
            self.rope_k = (
                rope_k if self.rope_k is None
                else torch.cat([self.rope_k, rope_k], dim=1)
            )
        self.n += k.shape[2]
        cap = self.cap
        if cap is not None and self.k.shape[2] > cap:
            self.k = self.k[:, :, -cap:]
            self.v = self.v[:, :, -cap:]
            if self.rope_k is not None:
                self.rope_k = self.rope_k[:, -cap:]


# --------------------------------------------------------------------------- #
# MLA-lite attention (global layers when mla_latent_dim > 0)
# --------------------------------------------------------------------------- #
class MLAAttention(nn.Module):
    """MLA-lite + chunk-summary sparse attention (ARCH §3, §4).

    Per token the KV story is `mla_latent_dim` (compressed latent, produced
    by the `k` linear — the LoRA hook) + `rope_dim` (decoupled `k_rope`
    channel carrying RoPE). Values ride the latent through `v`.

    Adapter-hook names (§10.2): q = queries, k = latent compressor,
    v = value up-projection, o = output (zero-init, as in the dense path).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, H, KV, D = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.H, self.KV, self.D = H, KV, D
        rd = _rope_dim(cfg)
        if not (0 < rd < D):
            raise ValueError(
                f"MLA needs 0 < rope_dim < head_dim (rope_dim={rd}, head_dim={D})"
            )
        self.rope_dim = rd
        nope = D - rd
        self.nope_dim = nope
        lat = cfg.mla_latent_dim

        self.q = nn.Linear(d, H * D, bias=False)
        self.k = nn.Linear(d, lat, bias=False)             # compressor (LoRA 'k')
        self.k_up = nn.Linear(lat, KV * nope, bias=False)  # nope up-projection
        self.k_rope = nn.Linear(d, rd, bias=False)         # decoupled rope key
        self.v = nn.Linear(lat, KV * D, bias=False)        # (LoRA 'v')
        self.o = nn.Linear(H * D, d, bias=False)
        self.q_norm = RMSNorm(D) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(nope) if cfg.qk_norm else nn.Identity()
        self.drop = nn.Dropout(cfg.dropout)
        self._mscale = 1.0
        if cfg.rope_scaling == "yarn" and cfg.rope_scale > 1.0:
            self._mscale = math.sqrt(1.0 + 0.1 * math.log(cfg.rope_scale))
        nn.init.zeros_(self.o.weight)

    def forward(
        self,
        x: torch.Tensor,                 # (B, T, d) — normed block input
        window: int,                     # real-token window (0 = full causal)
        cos: torch.Tensor,
        sin: torch.Tensor,
        rot_dim: int,
        indexer: ChunkIndexer | None = None,
        cache: AttnCache | None = None,
    ) -> torch.Tensor:
        B, T, d = x.shape
        H, KV, D, rd = self.H, self.KV, self.D, self.rope_dim
        nope, rep = self.nope_dim, H // KV

        q = self.q_norm(self.q(x).view(B, T, H, D).transpose(1, 2))
        q = apply_rope(q, cos, sin, rot_dim)

        lat = self.k(x)                                        # (B, T, L)
        k_nope = self.k_norm(self.k_up(lat).view(B, T, KV, nope).transpose(1, 2))
        k_rope = self.k_rope(x)                                # (B, T, rd)
        k_rope = apply_rope(k_rope.unsqueeze(1), cos, sin, rot_dim).squeeze(1)
        v = self.v(lat).view(B, T, KV, D).transpose(1, 2)

        if cache is not None:
            return self.o(self._score_cached(
                x, q, k_nope, k_rope, v, window, indexer, cache))

        if KV != H:
            k_nope = k_nope.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        # q layout after apply_rope is [rope | nope]; k must match
        k_full = torch.cat(
            [k_rope.unsqueeze(1).expand(-1, H, -1, -1), k_nope], dim=-1
        )
        scores = torch.matmul(q, k_full.transpose(-2, -1)) / math.sqrt(D)
        if self._mscale != 1.0:
            scores = scores * self._mscale

        # real-token mask: causal + optional sliding window
        idx = torch.arange(T, device=x.device)
        causal = idx[:, None] - idx[None, :]
        mask = causal >= 0
        if window > 0:
            mask = mask & (causal <= window)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))

        vs = [v]
        cs = self.cfg.chunk_size
        if indexer is not None and cs > 0 and T > 1:
            # Chunk summaries: query q may see summary of chunk s iff
            # s < chunk(q) — a chunk's summary pools ALL its tokens, so the
            # query's own chunk is excluded (no future leak). The window
            # already covers everything inside the query's chunk.
            n_chunks = (T + cs - 1) // cs
            cids = idx // cs                                   # (T,)
            pooled = (
                torch.zeros(B, n_chunks, d, device=x.device, dtype=x.dtype)
                .index_add(1, cids, x)
            )
            counts = torch.bincount(cids, minlength=n_chunks).to(x.dtype)
            pooled = pooled / counts.view(1, -1, 1)            # (B, n, d)

            s_lat = indexer(pooled)                            # (B, n, L)
            s_nope = self.k_norm(
                self.k_up(s_lat).view(B, n_chunks, KV, nope).transpose(1, 2)
            )
            s_rope = (
                torch.zeros(B, n_chunks, rd, device=x.device, dtype=k_rope.dtype)
                .index_add(1, cids, k_rope)
            ) / counts.view(1, -1, 1)                          # mean of rotated keys
            if KV != H:
                s_nope = s_nope.repeat_interleave(rep, dim=1)
            s_full = torch.cat(
                [s_rope.unsqueeze(1).expand(-1, H, -1, -1), s_nope], dim=-1
            )
            scores_s = torch.matmul(q, s_full.transpose(-2, -1)) / math.sqrt(D)
            if self._mscale != 1.0:
                scores_s = scores_s * self._mscale
            allow = (
                torch.arange(n_chunks, device=x.device)[None, :] < cids[:, None]
            )                                              # (T, n): s < chunk(q)
            scores_s = scores_s.masked_fill(~allow[None, None, :, :], float("-inf"))
            scores = torch.cat([scores, scores_s], dim=-1)

            v_sum = self.v(s_lat).view(B, n_chunks, KV, D).transpose(1, 2)
            if KV != H:
                v_sum = v_sum.repeat_interleave(rep, dim=1)
            vs.append(v_sum)

        v_full = torch.cat(vs, dim=-2)
        if self.cfg.logit_softcap > 0:
            cap = self.cfg.logit_softcap
            scores = cap * torch.tanh(scores / cap)
        attn = F.softmax(scores.float(), dim=-1).to(v_full.dtype)
        attn = self.drop(attn)
        out = torch.matmul(attn, v_full)
        out = out.transpose(1, 2).contiguous().view(B, T, H * D)
        return self.o(out)

    def _score_cached(self, x, q, k_nope, k_rope, v, window, indexer, cache):
        """Decode path: accumulate chunk state, append window keys, score
        new queries against real tokens + materialized earlier-chunk
        summaries (same `summary_chunk < query_chunk` rule as the forward).
        """
        B, T, d = x.shape
        H, KV, D, rd = self.H, self.KV, self.D, self.rope_dim
        nope, rep = self.nope_dim, H // KV
        cs = self.cfg.chunk_size
        base = cache.n                                  # absolute pos of x[:, 0]

        # per-chunk accumulators (never trimmed — summaries outlive the window)
        if indexer is not None and cs > 0:
            for i in range(T):
                c = (base + i) // cs
                if c not in cache.h_sum:
                    cache.h_sum[c] = x.new_zeros(B, d)
                    cache.rope_sum[c] = k_rope.new_zeros(B, rd)
                    cache.counts[c] = 0
                cache.h_sum[c] = cache.h_sum[c] + x[:, i]
                cache.rope_sum[c] = cache.rope_sum[c] + k_rope[:, i]
                cache.counts[c] += 1

        cache.append(k_nope, v, rope_k=k_rope)
        n = cache.n
        K, V, R = cache.k, cache.v, cache.rope_k
        N = K.shape[2]
        if KV != H:
            Ke = K.repeat_interleave(rep, dim=1)
            Ve = V.repeat_interleave(rep, dim=1)
        else:
            Ke, Ve = K, V
        KF = torch.cat(
            [R.unsqueeze(1).expand(-1, H, -1, -1), Ke], dim=-1
        )                                                # (B, H, N, D) [rope|nope]
        scores = torch.matmul(q, KF.transpose(-2, -1)) / math.sqrt(D)
        if self._mscale != 1.0:
            scores = scores * self._mscale
        cur = base + torch.arange(T, device=x.device)
        stored = torch.arange(n - N, n, device=x.device)
        dist = cur[:, None] - stored[None, :]
        mask = dist >= 0
        if window > 0:
            mask = mask & (dist <= window)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        vs = [Ve]

        # materialize summaries for every chunk strictly before the last
        # query's chunk (contiguous positions ⇒ those chunks are complete)
        if indexer is not None and cs > 0:
            for c in range((n - 1) // cs):
                if c in cache.summaries or cache.counts.get(c, 0) == 0:
                    continue
                cnt = cache.counts[c]
                s_lat = indexer((cache.h_sum[c] / cnt).unsqueeze(1))   # (B,1,L)
                kn = self.k_norm(
                    self.k_up(s_lat).view(B, 1, KV, nope).transpose(1, 2)
                )
                vs_s = self.v(s_lat).view(B, 1, KV, D).transpose(1, 2)
                rp = (cache.rope_sum[c] / cnt).unsqueeze(1)            # (B,1,rd)
                cache.summaries[c] = (kn, rp, vs_s)
            if cache.summaries:
                cids = sorted(cache.summaries)
                # stored shapes: kn/vs (B,KV,1,D) → concat on the summary
                # slot (dim 2); rp (B,1,rd) → concat on dim 1
                kn_s = torch.cat(
                    [cache.summaries[c][0] for c in cids], dim=2
                )                                                      # (B,KV,S,nope)
                rp_s = torch.cat([cache.summaries[c][1] for c in cids], dim=1)
                vs_s = torch.cat([cache.summaries[c][2] for c in cids], dim=2)
                if KV != H:
                    kn_s = kn_s.repeat_interleave(rep, dim=1)
                    vs_s = vs_s.repeat_interleave(rep, dim=1)
                ks_full = torch.cat(
                    [rp_s.unsqueeze(1).expand(-1, H, -1, -1), kn_s], dim=-1
                )
                scores_s = torch.matmul(q, ks_full.transpose(-2, -1)) / math.sqrt(D)
                if self._mscale != 1.0:
                    scores_s = scores_s * self._mscale
                cid_t = torch.tensor(cids, device=x.device)
                allow = cid_t[None, :] < (cur // cs)[:, None]          # (T, S)
                scores_s = scores_s.masked_fill(
                    ~allow[None, None, :, :], float("-inf")
                )
                scores = torch.cat([scores, scores_s], dim=-1)
                vs.append(vs_s)

        v_full = torch.cat(vs, dim=-2)
        if self.cfg.logit_softcap > 0:
            cap = self.cfg.logit_softcap
            scores = cap * torch.tanh(scores / cap)
        attn = F.softmax(scores.float(), dim=-1).to(v_full.dtype)
        attn = self.drop(attn)
        out = torch.matmul(attn, v_full)
        out = out.transpose(1, 2).contiguous().view(B, T, H * D)
        return self.o(out)


# --------------------------------------------------------------------------- #
# MoE FFN — fp32 router, aux-free EMA bias, z-loss, conditioning, onion rings
# --------------------------------------------------------------------------- #
class TROC1MoE(nn.Module):
    """Fine-grained experts + shared expert (ARCH §3, §5).

    Router is computed in fp32 (matmul forced out of autocast). The
    DeepSeek-V3-style aux-free balancing bias is a *buffer updated by rule*
    (EMA of selection frequency vs the uniform target), applied once per
    forward from the previous step's stats — never learned by backprop,
    never re-applied by checkpoint recompute.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.router = nn.Linear(d, cfg.n_experts, bias=False)
        self.cond_proj = nn.Linear(cfg.cond_dim, cfg.n_experts, bias=False)
        nn.init.zeros_(self.cond_proj.weight)      # inert until a module trains it
        self.shared = SwiGLU(d, cfg.shared_d_ff)
        self.experts = nn.ModuleList(
            [SwiGLU(d, cfg.expert_d_ff) for _ in range(cfg.n_experts)]
        )
        # aux-free balancing state (ruled, not learned — §3/§5)
        self.register_buffer("router_bias", torch.zeros(cfg.n_experts))
        self.register_buffer(
            "load_ema", torch.full((cfg.n_experts,), 1.0 / cfg.n_experts)
        )
        groups = cfg.expert_groups or derive_expert_groups(cfg.n_experts)
        self.register_buffer("expert_group", torch.tensor(groups, dtype=torch.long))
        self.z_w = cfg.router_z_loss_w
        self._last_freq: torch.Tensor | None = None   # stashed per forward

    def apply_pending_bias_update(self) -> None:
        """Apply the previous step's selection stats (called once per
        TROC1.forward, BEFORE this step's routing)."""
        if self._last_freq is None or self.cfg.router_bias_lr <= 0:
            return
        with torch.no_grad():
            a = self.cfg.router_bias_ema
            self.load_ema.mul_(a).add_(self._last_freq, alpha=1.0 - a)
            self.router_bias.add_(
                -self.cfg.router_bias_lr
                * (self.load_ema - 1.0 / self.cfg.n_experts)
            )

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, d = x.shape
        h = x.reshape(-1, d)                                   # (N, d)
        N = h.shape[0]
        E, k = self.cfg.n_experts, min(self.cfg.top_k, self.cfg.n_experts)

        # fp32 router (§3): force out of autocast for the matmul + routing
        amp_off = (
            torch.autocast(h.device.type, enabled=False)
            if h.device.type in ("cuda", "cpu")
            else _nullctx()
        )
        with amp_off:
            logits = F.linear(h.float(), self.router.weight.float())
            if cond is not None:
                bias = self.cond_proj(cond).float()           # (B, E)
                logits = logits + bias.unsqueeze(1).expand(
                    -1, T, -1
                ).reshape(-1, E)
            logits = logits + self.router_bias.float()
            scores, idx = torch.topk(logits, k, dim=-1)
            weights = F.softmax(scores, dim=-1)               # fp32

        if self.training:
            with torch.no_grad():
                freq = (
                    torch.bincount(idx.reshape(-1), minlength=E).float() / (N * k)
                )
            self._last_freq = freq.detach()

        # dispatch: sort slots by expert → one GEMM per live expert
        flat_idx = idx.reshape(-1)                            # (N*k,)
        flat_w = weights.reshape(-1)
        order = torch.argsort(flat_idx)
        counts = torch.bincount(flat_idx[order], minlength=E).tolist()  # 1 sync
        slots = torch.zeros(N * k, d, device=h.device, dtype=h.dtype)
        start = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            sl = order[start : start + c]
            seg = self.experts[e](h[sl // k]) * flat_w[sl].unsqueeze(-1)
            slots = slots.index_add(0, sl, seg)
            start += c
        out = slots.view(N, k, d).sum(dim=1) + self.shared(h)

        z = None
        if self.training:
            z = torch.logsumexp(logits, dim=-1).pow(2).mean()
        return out.view(B, T, d), z


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _sample(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    """Greedy (temperature<=0) or temperature/top-k sampling → (B, 1)."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k and top_k < logits.size(-1):
        thresh = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < thresh, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


# --------------------------------------------------------------------------- #
# MTP head (§3: 1–2 lightweight next-k heads → training signal + native draft)
# --------------------------------------------------------------------------- #
class MTPHead(nn.Module):
    """Predicts token t+k from trunk hidden h_t + embedding of token t.

    Shares the base lm_head (draft reuse), one small projection + norm.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)

    def forward(self, h: torch.Tensor, emb_tok: torch.Tensor) -> torch.Tensor:
        return self.norm(F.silu(self.proj(h)) + emb_tok)


# --------------------------------------------------------------------------- #
# block + backbone
# --------------------------------------------------------------------------- #
class TROC1Block(nn.Module):
    def __init__(self, cfg: ModelConfig, idx: int):
        super().__init__()
        self.cfg = cfg
        self.idx = idx
        self.is_mla = cfg.is_global_layer(idx) and cfg.mla_latent_dim > 0
        # MLA global layers keep a real-token window and reach beyond it via
        # chunk summaries; non-MLA global layers are full causal (window=0).
        self.window = cfg.window if self.is_mla else cfg.layer_window(idx)
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = MLAAttention(cfg) if self.is_mla else Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = TROC1MoE(cfg) if cfg.moe_enabled else SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rot_dim: int,
        cond: torch.Tensor | None = None,
        indexer: ChunkIndexer | None = None,
        cache: AttnCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm1(x)
        if isinstance(self.attn, MLAAttention):
            a = self.attn(h, self.window, cos, sin, rot_dim, indexer, cache=cache)
        else:
            a = self.attn(h, self.window, cos, sin, rot_dim, cache=cache)
        x = x + a
        z = None
        h2 = self.norm2(x)
        if isinstance(self.ffn, TROC1MoE):
            f, z = self.ffn(h2, cond)
        else:
            f = self.ffn(h2)
        return x + f, z


class TROC1(nn.Module):
    """The TROC-1 backbone (ARCH §3). See module docstring for the spec map."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)

        globals_ = [i for i in range(cfg.n_layers) if cfg.is_global_layer(i)]
        self._gpos = {idx: g for g, idx in enumerate(globals_)}
        n_idx = (
            (len(globals_) + cfg.indexer_every - 1) // cfg.indexer_every
            if cfg.mla_latent_dim > 0
            else 0
        )
        self.indexers = nn.ModuleList([ChunkIndexer(cfg) for _ in range(n_idx)])
        self.blocks = nn.ModuleList(
            [TROC1Block(cfg, i) for i in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # untied
        self.drop = nn.Dropout(cfg.dropout)
        self.mtp_heads = nn.ModuleList([MTPHead(cfg) for _ in range(cfg.mtp_heads)])
        # gradient checkpointing (same flag/semantics as TROCTiny)
        self.grad_checkpoint = False
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            # zero-init projections (attn.o / ffn.down) stay zero by design;
            # meta tensors skip the nonzero check (no data to reduce)
            if not m.weight.requires_grad:
                return
            if m.weight.device.type == "meta" or m.weight.abs().sum() > 0:
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------ #
    def _indexer_for(self, blk: TROC1Block) -> ChunkIndexer | None:
        if not blk.is_mla or not len(self.indexers):
            return None
        return self.indexers[self._gpos[blk.idx] // self.cfg.indexer_every]

    def forward(
        self,
        input_ids: torch.Tensor,               # (B, T)
        cond: torch.Tensor | None = None,      # (B, cond_dim) module conditioning
        targets: torch.Tensor | None = None,   # (B, T) — same ids as input_ids
        cache: list[AttnCache] | None = None,  # decode-only (see generate)
    ) -> dict[str, Any]:
        if cache is not None and targets is not None:
            raise ValueError("cache is decode-only (generate); pass targets=None")
        B, T = input_ids.shape
        x = self.drop(self.embed(input_ids))
        offset = cache[0].n if cache else 0     # absolute position of token 0
        cos, sin, rot_dim = build_rope(
            self.cfg.head_dim, self.cfg.rope_fraction, self.cfg.rope_theta,
            offset + T, input_ids.device, x.dtype,
            scaling=self.cfg.rope_scaling, scale=self.cfg.rope_scale,
        )
        if offset:
            cos, sin = cos[offset:], sin[offset:]

        # aux-free router bias: apply the PREVIOUS step's load stats exactly
        # once, before this step's routing (checkpoint-safe by construction).
        if self.training and cache is None:
            for blk in self.blocks:
                if isinstance(blk.ffn, TROC1MoE):
                    blk.ffn.apply_pending_bias_update()

        zs: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            indexer = self._indexer_for(blk)
            blk_cache = cache[i] if cache is not None else None
            if self.grad_checkpoint and self.training and cache is None:
                from torch.utils.checkpoint import checkpoint

                x, z = checkpoint(
                    blk, x, cos, sin, rot_dim, cond, indexer,
                    use_reentrant=False,
                )
            else:
                x, z = blk(x, cos, sin, rot_dim, cond, indexer, cache=blk_cache)
            if z is not None:
                zs.append(z)

        h = self.final_norm(x)
        logits = self.lm_head(h)                # (B, T, V)
        out: dict[str, Any] = {"logits": logits}

        if targets is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                targets[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            if zs and self.training:
                z = torch.stack(zs).sum()
                out["z_loss"] = z
                loss = loss + self.cfg.router_z_loss_w * z
            if self.mtp_heads and self.training:
                mtp = self._mtp_loss(targets, h)
                out["mtp_loss"] = mtp
                loss = loss + self.cfg.mtp_loss_w * mtp
            out["loss"] = loss
        return out

    def _mtp_loss(self, ids: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Head k predicts ids[p+k] from (h[p], embed(ids[p])) — next-k heads."""
        T = ids.size(1)
        emb = self.embed(ids)
        V = self.cfg.vocab_size
        total: torch.Tensor | None = None
        for k, head in enumerate(self.mtp_heads, start=1):
            if T - k < 1:
                continue
            z = head(h[:, : T - k], emb[:, : T - k])
            logits = self.lm_head(z)
            lk = F.cross_entropy(
                logits.reshape(-1, V), ids[:, k:].reshape(-1)
            )
            total = lk if total is None else total + lk
        if total is None:
            return torch.zeros((), device=h.device)
        return total / len(self.mtp_heads)

    # ------------------------------------------------------------------ #
    def new_cache(self) -> list[AttnCache]:
        """Fresh per-layer decode caches (one call per generate())."""
        return [
            AttnCache("mla" if isinstance(blk.attn, MLAAttention) else "plain",
                      blk.window)
            for blk in self.blocks
        ]

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,              # (B, T_prompt)
        max_new_tokens: int = 64,
        temperature: float = 0.0,              # 0 → greedy
        top_k: int = 0,
        eos_id: int | None = None,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Incremental decode with the KV cache: prefill the prompt in one
        pass, then one cached step per token. Returns prompt + generated
        ids (stops early if every batch row emits `eos_id`)."""
        if seed is not None:
            torch.manual_seed(seed)
        was_training = self.training
        self.eval()
        try:
            caches = self.new_cache()
            ids = prompt_ids
            logits = self(ids, cache=caches)["logits"][:, -1, :]
            for i in range(max_new_tokens):
                nxt = _sample(logits, temperature, top_k)           # (B, 1)
                ids = torch.cat([ids, nxt], dim=1)
                if eos_id is not None and bool((nxt == eos_id).all()):
                    break
                if i < max_new_tokens - 1:
                    logits = self(nxt, cache=caches)["logits"][:, -1, :]
            return ids
        finally:
            if was_training:
                self.train()

    def num_params(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel() for p in self.parameters() if p.requires_grad or not trainable_only
        )

    def param_report(self) -> dict[str, int]:
        """Exact parameter accounting: totals, per-family buckets, and the
        active-parameter figure for the MoE envelope (top-k routed share)."""
        cfg = self.cfg
        E = cfg.n_experts if cfg.moe_enabled else 1
        k = cfg.top_k if cfg.moe_enabled else 0
        rep: dict[str, int] = {
            "total": 0, "embeddings": 0, "lm_head": 0, "attention": 0,
            "ffn_shared": 0, "ffn_routed": 0, "ffn_routed_active": 0,
            "router": 0, "indexer": 0, "mtp": 0, "other": 0,
        }
        for name, p in self.named_parameters():
            n = p.numel()
            rep["total"] += n
            if name.startswith("embed."):
                rep["embeddings"] += n
            elif name.startswith("lm_head."):
                rep["lm_head"] += n
            elif ".attn." in name:
                rep["attention"] += n
            elif ".ffn.experts." in name:
                rep["ffn_routed"] += n
                rep["ffn_routed_active"] += n * k // E
            elif ".ffn.shared." in name:
                rep["ffn_shared"] += n
            elif ".ffn." in name:                       # router + cond_proj
                rep["router"] += n
            elif name.startswith("indexers."):
                rep["indexer"] += n
            elif name.startswith("mtp_heads."):
                rep["mtp"] += n
            else:                                      # norms
                rep["other"] += n
        rep["active_core"] = (
            rep["attention"] + rep["ffn_shared"] + rep["ffn_routed_active"]
            + rep["router"] + rep["indexer"] + rep["other"]
        )
        rep["active"] = rep["active_core"] + rep["embeddings"] + rep["lm_head"]
        return rep

    def set_module_conditioning_enabled(self, enabled: bool) -> None:
        """Future modules train cond_proj; base v1.0 keeps it frozen at zero."""
        for blk in self.blocks:
            if isinstance(blk.ffn, TROC1MoE):
                blk.ffn.cond_proj.weight.requires_grad_(enabled)


# --------------------------------------------------------------------------- #
# reference configs
# --------------------------------------------------------------------------- #
def troc_m_config(vocab_size: int | None = None, **overrides) -> ModelConfig:
    """TROC-M flagship reference config — ARCH §3 worked math (d=1024, L=32).

    Expected envelope (verified by tests against exact counts):
      attention ≈ 84-85M · shared expert ≈ 151M · routed ≈ 1.61B
      total ≈ 1.9-2.0B (+embed/MTP ≈ 1.98-2.05B at vocab 32k+512)
      active  ≈ 340M core / ≈ 407M with embeddings (top-2 routing)
    """
    n_experts = overrides.pop("n_experts", 32)
    expert_groups = overrides.pop("expert_groups", None) or derive_expert_groups(
        n_experts
    )
    base = dict(
        name="troc-m",
        d_model=1024,
        n_layers=32,
        n_heads=16,
        n_kv_heads=4,
        head_dim=64,
        d_ff=2730,                       # dense-staging FFN (§6 dense-first)
        window=4096,                     # local sliding window (§3)
        global_every=6,                  # 5 local : 1 global (Gemma-style)
        rope_fraction=0.5,               # partial RoPE (25-50% §3)
        rope_theta=10000.0,
        rope_scaling="none",             # "yarn" + rope_scale>1 at long-ctx phase
        qk_norm=True,
        logit_softcap=30.0,
        norm_eps=1e-5,
        dropout=0.0,
        moe_enabled=True,
        n_experts=n_experts,
        top_k=2,
        expert_d_ff=512,
        shared_d_ff=1536,
        expert_groups=expert_groups,
        router_z_loss_w=1e-3,
        cond_dim=64,
        vocab_size=vocab_size if vocab_size is not None else RESERVED + 32000,
        tie_embeddings=False,
        mtp_heads=2,                     # §3: 1-2 lightweight next-k heads
        mtp_loss_w=0.3,
        mla_latent_dim=512,              # MLA-lite on global layers
        chunk_size=64,                   # chunk-summary sparse extension
        indexer_every=4,                 # 1 shared indexer per 4 global layers
    )
    base.update(overrides)
    cfg = ModelConfig(**base)
    cfg.validate()
    return cfg


def troc1_config(vocab_size: int | None = None, **overrides) -> ModelConfig:
    """TROC1-mid — the TPU trainer config (ARCH §3 structure, sized to fit
    ONE TPU v5e-8 chip with AdamW fp32: ≈372M total → ~6 GB optimizer+weights
    on 16 GB HBM, gradient-checkpointed).

    Same architecture class as the flagship (MLA global layers + chunk
    summaries + MoE + MTP), just narrower/shaller:
      d=768, L=24, 8 experts top-2 (d_ff 512) + shared 1024, MTP=2.
    Verified envelope (meta test): total 3.4–4.3e8, active 1.7–2.7e8.
    """
    n_experts = overrides.pop("n_experts", 8)
    expert_groups = overrides.pop("expert_groups", None) or derive_expert_groups(
        n_experts
    )
    base = dict(
        name="troc1-mid",
        d_model=768,
        n_layers=24,
        n_heads=12,
        n_kv_heads=4,
        head_dim=64,
        d_ff=2048,
        window=4096,
        global_every=6,
        rope_fraction=0.5,
        qk_norm=True,
        logit_softcap=30.0,
        moe_enabled=True,
        n_experts=n_experts,
        top_k=2,
        expert_d_ff=512,
        shared_d_ff=1024,
        expert_groups=expert_groups,
        cond_dim=64,
        vocab_size=vocab_size if vocab_size is not None else RESERVED + 32000,
        mtp_heads=2,
        mtp_loss_w=0.3,
        mla_latent_dim=256,
        chunk_size=64,
        indexer_every=4,
    )
    base.update(overrides)
    cfg = ModelConfig(**base)
    cfg.validate()
    return cfg
