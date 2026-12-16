"""TROC-1 model/training configuration — versioned, module-ready from day 1.

Binding decisions (docs/ARCHITECTURE.md §3, §10):

* Reserved vocabulary is laid out once and never moves (adding tokens after
  Base v1.0 would resize embeddings and break every module).
* Adapter hook points are declared by the config itself (`adapter_manifest`)
  so exports can never silently fuse them away.
* The MoE router accepts a module-conditioning vector `c` (default zero) so
  T2 expert-packs plug in later with zero architecture change.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

# --------------------------------------------------------------------------- #
# Schema versions (bump only via PR; every checkpoint records both)
# --------------------------------------------------------------------------- #
ARCH_VERSION = "1.0"
ADAPTER_API = 1

# --------------------------------------------------------------------------- #
# Reserved vocabulary layout — FROZEN. Golden values; changing them is a
# breaking arch change requiring a new arch_version.
# --------------------------------------------------------------------------- #
PAD_ID = 0
EOS_ID = 1
BOS_ID = 2

# ids 3..15 (13 core specials)
CORE_SPECIALS_START = 3
CORE_SPECIALS = [
    "<|think|>",
    "<|crit|>",
    "<|cite|>",
    "<|retrieve|>",
    "<|tool|>",
    "<|tool_result|>",
    "<|sep|>",
    "<|base|>",
    "<|think_lang|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|mod_cond|>",
]  # ids 3..15

MOD_START = 16        # <|mod:00|> .. <|mod:63|>
MOD_COUNT = 64

LANG_START = 80       # <|lang:000|> .. <|lang:255|>
LANG_COUNT = 256

RESERVED = 512        # learned subword vocab starts at id 512


def mod_token(i: int) -> str:
    if not 0 <= i < MOD_COUNT:
        raise ValueError(f"module token index {i} out of range 0..{MOD_COUNT - 1}")
    return f"<|mod:{i:02d}|>"


def lang_token(i: int) -> str:
    if not 0 <= i < LANG_COUNT:
        raise ValueError(f"language token index {i} out of range 0..{LANG_COUNT - 1}")
    return f"<|lang:{i:03d}|>"


def is_reserved_id(token_id: int) -> bool:
    return 0 <= token_id < RESERVED


def derive_expert_groups(n_experts: int) -> list[int]:
    """Stable onion-ring assignment (§10.7): 0=general, 1=language, 2=domain.

    Deterministic given n_experts — the same expert index always lands in the
    same ring across checkpoints, which is what T2 expert-packs bind to.
    """
    if n_experts < 1:
        raise ValueError("n_experts must be >= 1")
    return [i * 3 // n_experts for i in range(n_experts)]


def reserved_layout() -> dict[str, Any]:
    """Golden layout — asserted by tests so it can never drift."""
    return {
        "pad": PAD_ID,
        "eos": EOS_ID,
        "bos": BOS_ID,
        "core_specials": (CORE_SPECIALS_START, CORE_SPECIALS_START + len(CORE_SPECIALS) - 1),
        "mod": (MOD_START, MOD_START + MOD_COUNT - 1),
        "lang": (LANG_START, LANG_START + LANG_COUNT - 1),
        "reserved": RESERVED,
    }


# --------------------------------------------------------------------------- #
# Model config
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    # identity ---------------------------------------------------------------
    arch_version: str = ARCH_VERSION
    adapter_api: int = ADAPTER_API
    name: str = "troc-m"

    # width / depth ----------------------------------------------------------
    d_model: int = 1024
    n_layers: int = 32
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 64

    # dense FFN (used when moe_enabled=False and as shared-expert default) ---
    d_ff: int = 3584

    # attention layout -------------------------------------------------------
    # per-layer window: layers where (idx+1) % global_every == 0 are GLOBAL
    # (window=0 → full causal); all others are local sliding windows.
    window: int = 4096
    global_every: int = 6
    rope_fraction: float = 0.5          # fraction of head dims carrying RoPE
    rope_theta: float = 10000.0
    rope_scaling: str = "none"          # none | yarn  (staged long-ctx phase)
    qk_norm: bool = True
    logit_softcap: float = 30.0         # 0 disables
    norm_eps: float = 1e-5
    dropout: float = 0.0                # pretrain runs at 0

    # MoE -------------------------------------------------------------------
    moe_enabled: bool = False           # dense-first staging (ARCH §6)
    n_experts: int = 32
    top_k: int = 2
    expert_d_ff: int = 512
    shared_d_ff: int = 1536
    router_z_loss_w: float = 1e-3
    router_aux_free: bool = True        # DeepSeek-style per-expert bias
    # module conditioning: logits += cond_proj(c); c is (B, cond_dim), default 0
    cond_dim: int = 64

    # output -----------------------------------------------------------------
    vocab_size: int = RESERVED + 65536  # reserved + learned subwords
    tie_embeddings: bool = False        # untied: cleaner module interface (§10.4)

    # multi-token prediction heads (training signal + native draft model) ----
    mtp_heads: int = 0                  # enabled from Phase 6
    mtp_loss_w: float = 0.3             # weight of the MTP auxiliary loss

    # TROC-1 backbone extras (ARCH §3) --------------------------------------
    mla_latent_dim: int = 0             # >0: global layers use MLA-lite latent KV
    chunk_size: int = 0                 # >0: chunk-summary sparse attention (MLA layers)
    indexer_every: int = 4              # global layers sharing one chunk indexer (IndexShare)
    rope_scale: float = 1.0             # YaRN extension factor (rope_scaling="yarn")
    router_bias_lr: float = 1e-3        # aux-free EMA router-bias update rate (DeepSeek-V3 style)
    router_bias_ema: float = 0.9        # EMA decay of expert selection frequency
    # onion-ring expert groups: 0=general, 1=language, 2=domain (§10.7, stable IDs)
    expert_groups: list[int] = field(default_factory=list)

    # provenance (filled at checkpoint time) ---------------------------------
    git_sha: str = ""
    config_hash: str = field(default="", compare=False)

    # ---------------- validation ------------------------------------------ #
    def validate(self) -> None:
        errs: list[str] = []
        if self.d_model != self.n_heads * self.head_dim:
            errs.append(f"d_model({self.d_model}) != n_heads*head_dim({self.n_heads}*{self.head_dim})")
        if self.n_heads % self.n_kv_heads != 0:
            errs.append("n_heads must be divisible by n_kv_heads")
        if self.vocab_size < RESERVED:
            errs.append(f"vocab_size {self.vocab_size} < RESERVED {RESERVED}")
        if not (0.0 <= self.rope_fraction <= 1.0):
            errs.append("rope_fraction must be in [0,1]")
        if self.global_every < 1:
            errs.append("global_every must be >= 1")
        if self.window < 0:
            errs.append("window must be >= 0 (0 = full causal)")
        if self.n_layers < 1:
            errs.append("n_layers must be >= 1")
        if self.moe_enabled:
            if not (2 <= self.n_experts <= 4096):
                errs.append("n_experts must be in [2, 4096]")
            if not (1 <= self.top_k <= self.n_experts):
                errs.append("top_k must be in [1, n_experts]")
            if self.expert_d_ff < 1 or self.shared_d_ff < 1:
                errs.append("expert/shared d_ff must be >= 1")
        if self.cond_dim < 1:
            errs.append("cond_dim must be >= 1")
        if self.tie_embeddings:
            errs.append("tie_embeddings must stay False (module interface, §10.4)")
        # reserved layout must never drift
        if CORE_SPECIALS_START + len(CORE_SPECIALS) > MOD_START:
            errs.append("core specials overflow into mod range")
        if MOD_START + MOD_COUNT > LANG_START:
            errs.append("mod range overflows into lang range")
        if LANG_START + LANG_COUNT > RESERVED:
            errs.append("lang range exceeds RESERVED")
        if len(CORE_SPECIALS) != 13:
            errs.append("core specials count changed — arch breaking change")
        # TROC-1 backbone extras (ARCH §3)
        if self.mla_latent_dim < 0:
            errs.append("mla_latent_dim must be >= 0")
        if self.chunk_size < 0:
            errs.append("chunk_size must be >= 0")
        if self.chunk_size and self.mla_latent_dim == 0:
            errs.append("chunk_size>0 requires mla_latent_dim>0 (summaries ride MLA layers)")
        if self.chunk_size and self.window and self.chunk_size > self.window:
            errs.append("chunk_size must be <= window (own chunk must be window-visible)")
        if self.indexer_every < 1:
            errs.append("indexer_every must be >= 1")
        if self.rope_scaling not in ("none", "yarn"):
            errs.append("rope_scaling must be none|yarn")
        if self.rope_scale < 1.0:
            errs.append("rope_scale must be >= 1.0")
        if self.mtp_loss_w < 0.0:
            errs.append("mtp_loss_w must be >= 0")
        if not (0 <= self.mtp_heads <= 4):
            errs.append("mtp_heads must be in [0, 4]")
        if self.router_bias_lr < 0.0:
            errs.append("router_bias_lr must be >= 0")
        if not (0.0 < self.router_bias_ema < 1.0):
            errs.append("router_bias_ema must be in (0, 1)")
        if self.expert_groups:
            if len(self.expert_groups) != self.n_experts:
                errs.append(
                    f"expert_groups length {len(self.expert_groups)} != n_experts {self.n_experts}"
                )
            if any(g not in (0, 1, 2) for g in self.expert_groups):
                errs.append("expert_groups must be onion-ring ids 0/1/2 (§10.7)")
        if errs:
            raise ValueError("invalid ModelConfig:\n  - " + "\n  - ".join(errs))

    # ---------------- helpers ---------------------------------------------- #
    def adapter_manifest(self) -> dict[str, Any]:
        """The frozen contract for T1 cartridges (§10.2). Export paths must
        keep these linears LoRA-able; spikes verify on a stand-in base."""
        targets = ["attn.q", "attn.k", "attn.v", "attn.o", "ffn.gate", "ffn.up", "ffn.down"]
        return {
            "adapter_api": ADAPTER_API,
            "targets": targets,
            "max_rank": 64,
            "note": "ffn.* targets apply to experts and the shared expert when MoE is on",
        }

    def is_global_layer(self, idx: int) -> bool:
        return (idx + 1) % self.global_every == 0

    def layer_window(self, idx: int) -> int:
        """0 means full causal attention."""
        return 0 if self.is_global_layer(idx) else self.window

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_json(cls, s: str) -> "ModelConfig":
        return cls.from_dict(json.loads(s))

    def compute_hash(self) -> str:
        """Stable hash of architectural fields (provenance fields excluded)."""
        d = self.to_dict()
        for k in ("git_sha", "config_hash"):
            d.pop(k, None)
        blob = json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def with_provenance(self, git_sha: str) -> "ModelConfig":
        cfg = ModelConfig.from_dict(self.to_dict())
        cfg.git_sha = git_sha
        cfg.config_hash = cfg.compute_hash()
        cfg.validate()
        return cfg
