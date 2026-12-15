"""Module (cartridge) contract — exists from Phase 0, zero modules inside.

See docs/ARCHITECTURE.md §10. A cartridge is a small, versioned, signed
artifact that extends Base@<freeze> without touching architecture:

  T0 prompt        — pure config (prompts/examples/tool configs), no weights
  T1 lora          — low-rank adapter, binds to a frozen base weights-hash
  T2 expert_pack   — gated onion expert group (Phase 7), biases the router
  T3 specialist    — task-vector / cascade (only if ever needed)

Validation here is intentionally strict: the registry must never accept a
module that could silently break against the base.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import ADAPTER_API, MOD_COUNT, ModelConfig

MODULE_TYPES = ("prompt", "lora", "expert_pack", "specialist")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_CHECKSUM_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_BASE_COMPAT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*@[A-Za-z0-9._-]+$")


@dataclass
class ModuleSpec:
    """Parsed `module.yaml`."""

    id: str
    type: str
    version: str
    base_compat: str                    # e.g. "troc-m@ckpt-014" — binds to frozen base
    data_licenses: list[str] = field(default_factory=list)
    eval_card: dict[str, Any] = field(default_factory=dict)
    checksum: str = ""                  # sha256:... (required for weighted types)
    rank: int | None = None             # lora only
    target_layers: list[str] = field(default_factory=list)  # subset of adapter manifest
    activation_token: str | None = None  # e.g. "<|mod:03|>" (must be reserved)
    size_mb: float | None = None
    description: str = ""

    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModuleSpec":
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown module fields: {sorted(unknown)}")
        missing = [k for k in ("id", "type", "version", "base_compat") if k not in d]
        if missing:
            raise ValueError(f"module missing required fields: {missing}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in (None, "", [], {})}

    # ------------------------------------------------------------------ #
    def validate(self, arch: ModelConfig | None = None) -> list[str]:
        """Return a list of problems (empty = valid)."""
        errs: list[str] = []

        if not _ID_RE.match(self.id):
            errs.append(f"id {self.id!r} must match {_ID_RE.pattern}")
        if self.type not in MODULE_TYPES:
            errs.append(f"type {self.type!r} not in {MODULE_TYPES}")
        if not self.version:
            errs.append("version is required")
        if not _BASE_COMPAT_RE.match(self.base_compat):
            errs.append(
                f"base_compat {self.base_compat!r} must be '<name>@<ckpt>' "
                "(modules bind to a frozen base, §10.6)"
            )

        weighted = self.type in ("lora", "expert_pack", "specialist")
        if weighted and not self.checksum:
            errs.append("weighted modules require a sha256 checksum")
        if self.checksum and not _CHECKSUM_RE.match(self.checksum):
            errs.append(f"checksum {self.checksum!r} must be sha256:<64 hex>")

        if self.type == "lora":
            if self.rank is None or not (1 <= (self.rank or 0) <= 64):
                errs.append("lora rank must be in [1, 64] (adapter max_rank)")
            if not self.target_layers:
                errs.append("lora module must declare target_layers")
            elif arch is not None:
                allowed = set(arch.adapter_manifest()["targets"])
                bad = [t for t in self.target_layers if t not in allowed]
                if bad:
                    errs.append(f"target_layers not in frozen manifest: {bad}")

        if self.type == "prompt" and not self.data_licenses:
            errs.append("prompt modules still need data_licenses (provenance)")

        if self.activation_token is not None:
            m = re.match(r"^<\|mod:(\d{2})\|>$", self.activation_token)
            if not m:
                errs.append("activation_token must look like <|mod:NN|>")
            elif int(m.group(1)) >= MOD_COUNT:
                errs.append(f"activation_token index >= {MOD_COUNT} (reserved range)")

        if self.type != "prompt" and not self.data_licenses:
            errs.append("data_licenses required for weighted modules")

        return errs


def load_module(path: str | Path, arch: ModelConfig | None = None) -> ModuleSpec:
    """Load and validate a module.yaml. Raises ValueError on any problem."""
    import yaml  # local import: orchestration env has PyYAML

    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: module file must be a mapping")
    spec = ModuleSpec.from_dict(raw)
    errs = spec.validate(arch)
    if errs:
        raise ValueError(f"{path}: invalid module:\n  - " + "\n  - ".join(errs))
    return spec
