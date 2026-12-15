"""Tokenizer fertility + script coverage (ARCH §7 gate, §13-C3).

The fertility gate must pass BEFORE the vocabulary is frozen at Base v1.0 —
it is the one data mistake that cannot be fixed later. These helpers give a
tokenizer-independent first-order measure (chars/token) plus script shares;
the real SentencePiece fertility check reuses `fertility_report` with a real
tokenizer callable.
"""

from __future__ import annotations

import re
from typing import Callable

# Unicode script ranges (first-order detection — no external deps)
_SCRIPT_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("devanagari", ((0x0900, 0x097F), (0xA8E0, 0xA8FF))),
    ("latin", ((0x0041, 0x024F),)),
    ("cjk", ((0x4E00, 0x9FFF), (0x3040, 0x30FF), (0xAC00, 0xD7AF))),
    ("cyrillic", ((0x0400, 0x04FF),)),
    ("arabic", ((0x0600, 0x06FF), (0x0750, 0x077F))),
    ("greek", ((0x0370, 0x03FF),)),
)

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def detect_script(text: str) -> str:
    """Dominant script label for a text ('latin' default, 'mixed' on tie-ish)."""
    counts: dict[str, int] = {}
    for ch in text:
        if not ch.isalpha():
            continue
        o = ord(ch)
        for name, ranges in _SCRIPT_RANGES:
            if any(lo <= o <= hi for lo, hi in ranges):
                counts[name] = counts.get(name, 0) + 1
                break
    if not counts:
        return "unknown"
    top, n = max(counts.items(), key=lambda kv: kv[1])
    total = sum(counts.values())
    return top if n / total >= 0.6 else "mixed"


def tokens_of(text: str, tokenizer: Callable[[str], list[str]] | None = None) -> list[str]:
    if tokenizer is not None:
        return tokenizer(text)
    return _WORD_RE.findall(text)


def chars_per_token(text: str, tokenizer: Callable[[str], list[str]] | None = None) -> float:
    toks = tokens_of(text, tokenizer)
    if not toks:
        return 0.0
    return round(len(text) / len(toks), 3)


def fertility_report(docs_by_lang: dict[str, list[str]],
                     tokenizer: Callable[[str], list[str]] | None = None) -> dict:
    """Per-language fertility + script + token totals."""
    report: dict[str, dict] = {}
    for lang, docs in docs_by_lang.items():
        joined = "\n".join(docs)
        toks = tokens_of(joined, tokenizer)
        report[lang] = {
            "docs": len(docs),
            "chars": len(joined),
            "tokens": len(toks),
            "chars_per_token": round(len(joined) / len(toks), 3) if toks else 0.0,
            "script": detect_script(joined),
        }
    return report


def fertility_gate(report: dict[str, dict], max_cpt: float = 6.0,
                   min_tokens: int = 1000) -> list[str]:
    """Return problems (empty = pass).

    max_cpt: upper bound on chars/token for the DEFAULT tokenizer (a real
    SentencePiece run sets its own bound vs a word-baseline ratio).
    min_tokens: each reported language must contribute enough signal.
    """
    problems: list[str] = []
    if not report:
        problems.append("empty fertility report")
    for lang, row in report.items():
        if row["tokens"] < min_tokens:
            problems.append(f"{lang}: only {row['tokens']} tokens (< {min_tokens})")
        if row["chars_per_token"] > max_cpt:
            problems.append(
                f"{lang}: chars/token {row['chars_per_token']} > {max_cpt} "
                "(tokenizer will fragment this script)"
            )
        if row["script"] == "unknown":
            problems.append(f"{lang}: no alphabetic characters detected")
    return problems
