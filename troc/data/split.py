"""Deterministic document-level held-out split.

Runs AFTER dedup (ARCH §13 dedup-before-split): near-duplicates are already
collapsed, so the eval side cannot leak a near-mirror of a training doc.

Properties:
  * document-level — a doc is wholly train or wholly eval (no partial docs)
  * per-language stratified — every language with enough docs contributes
    eval docs, so per-language ppl has data on both sides
  * hash-stable — membership is sha256(seed:key), so adding new docs never
    moves an existing doc across the split (corpus v1.1+ stays comparable)
"""

from __future__ import annotations

import hashlib
from typing import Any

DEFAULT_FRAC = 0.01


def _bucket(key: str, seed: int) -> float:
    """Deterministic uniform in [0, 1) from (seed, doc key)."""
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def held_out_split(
    docs: list[dict[str, Any]],
    frac: float = DEFAULT_FRAC,
    seed: int = 13,
    min_eval: int = 1,
    min_train_keep: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split docs into (train, eval), stratified per language.

    Guarantees per language group with n docs:
      * n < 2*min_train_keep → all train (too small to split)
      * otherwise ≥ min_eval eval docs and ≥ min_train_keep train docs
    """
    if not 0.0 < frac < 1.0:
        raise ValueError(f"frac must be in (0,1), got {frac}")

    by_lang: dict[str, list[dict[str, Any]]] = {}
    for d in docs:
        by_lang.setdefault(str(d.get("lang") or "und"), []).append(d)

    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    for lang in sorted(by_lang):
        group = sorted(by_lang[lang], key=lambda r: str(r.get("key", "")))
        n = len(group)
        if n < 2 * min_train_keep:
            train.extend(group)
            continue
        eval_docs = [d for d in group if _bucket(str(d.get("key", "")), seed) < frac]
        # floor guarantees (small langs, unlucky hashes)
        if len(eval_docs) < min_eval:
            eval_docs = group[-min_eval:]
        if n - len(eval_docs) < min_train_keep:
            eval_docs = eval_docs[: max(0, n - min_train_keep)]
        eval_set = {id(d) for d in eval_docs}
        for d in group:
            (eval_ if id(d) in eval_set else train).append(d)
    return train, eval_
