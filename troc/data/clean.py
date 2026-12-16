"""Text cleaning + quality heuristics (ARCH §7 pipeline step 3–5)."""

from __future__ import annotations

import math
import re
import unicodedata

# Gutenberg boilerplate markers (EN + common variants)
_GUT_START = re.compile(
    r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", re.IGNORECASE
)
_GUT_END = re.compile(
    r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", re.IGNORECASE
)

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH = re.compile(r"[​‌‍﻿­]")
_MULTI_NL = re.compile(r"\n{3,}")
_MULTI_SPACE = re.compile(r"[^\S\n]{2,}")


def strip_gutenberg(text: str) -> str:
    """Remove Project Gutenberg header/footer if present (identity otherwise)."""
    m = _GUT_START.search(text)
    if m:
        text = text[m.end():]
    m = _GUT_END.search(text)
    if m:
        text = text[: m.start()]
    return text


def normalize_text(text: str) -> str:
    """NFC, control/zero-width removal, whitespace collapse. Deterministic."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def quality_score(text: str) -> float:
    """0..1 heuristic: length, printable ratio, word-shape, entropy."""
    if not text:
        return 0.0
    n = len(text)
    printable = sum(1 for c in text if c.isprintable() or c in "\n\t") / n
    words = re.findall(r"\S+", text)
    if not words:
        return 0.0
    avg_word = sum(len(w) for w in words) / len(words)
    word_shape = 1.0 if 2.5 <= avg_word <= 12.0 else 0.3
    ent = _shannon_entropy(text[:4096])
    ent_score = min(ent / 4.5, 1.0)          # healthy prose ≈ 3.5–4.5 bits/char
    len_score = min(n / 2000, 1.0)           # reward ≥2k chars, penalize slivers
    return round(0.3 * printable + 0.25 * word_shape + 0.25 * ent_score + 0.2 * len_score, 4)


def is_junk(text: str, min_score: float = 0.45, min_chars: int = 400) -> bool:
    """Cheap reject for boilerplate/pipeline junk before dedup."""
    if len(text) < min_chars:
        return True
    return quality_score(text) < min_score


# --- wikitext (Wikipedia dumps arrive as raw markup) ----------------------- #
_WIKI_REF = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_WIKI_REF_SELF = re.compile(r"<ref[^>]*/>", re.IGNORECASE)
_WIKI_FILE = re.compile(r"\[\[(?:File|Image|फ़ाइल|छवि):[^\]]*\]\]", re.IGNORECASE)
_WIKI_URL = re.compile(r"\[\[(?:https?|mailto):[^\]]*\]\]")
_WIKI_TEMPLATE = re.compile(r"\{\{[^{}]{0,400}\}\}", re.DOTALL)
_WIKI_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]|]+)\]\]")
_WIKI_HEAD = re.compile(r"^={2,6}\s*([^=]+?)\s*=+\s*$", re.MULTILINE)
_WIKI_BOLD_ITALIC = re.compile(r"'{2,5}")
_WIKI_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")


def strip_wikitext(text: str) -> str:
    """Best-effort wikitext → plain text (deterministic, lossy by design).

    Removes refs/files/templates/HTML tags, unwraps links and headings.
    Nested templates are unwrapped by a bounded number of passes.
    """
    text = _WIKI_REF.sub("", text)
    text = _WIKI_REF_SELF.sub("", text)
    text = _WIKI_FILE.sub("", text)
    text = _WIKI_URL.sub("", text)
    for _ in range(4):
        new = _WIKI_TEMPLATE.sub("", text)
        if new == text:
            break
        text = new
    text = _WIKI_LINK.sub(r"\1", text)
    text = _WIKI_HEAD.sub(r"\1", text)
    text = _WIKI_BOLD_ITALIC.sub("", text)
    text = _WIKI_HTML_TAG.sub("", text)
    return text
