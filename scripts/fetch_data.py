#!/usr/bin/env python3
"""Fetch license-safe raw sources into data/raw/ (ARCH §7 step 1–2).

Sources (registry-enforced; blocked sources are refused):
  * gutenberg — pg_catalog.csv → per-book plain text (PD / per-book license)
  * wikipedia — streaming dump prefix (any wiki; early-stop after N pages so
    huge dumps like enwiki only read a cheap prefix)

Output layout:
  data/raw/<source>/<lang>/<id>.txt
  data/raw/fetch_manifest.jsonl   (append-only: url, license, lang, sha256…)

Resumable: existing files are skipped. Polite rate limit on gutenberg.org.
"""

from __future__ import annotations

import argparse
import bz2
import csv
import hashlib
import io
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from troc.data.sources import get_source  # noqa: E402

UA = {"User-Agent": "TROC-corpus-fetcher/0.1 (open research; github.com/zarodugan-alt/Troc)"}
RETRIES = 3


def log(msg: str) -> None:
    print(msg, flush=True)


def get(url: str, stream: bool = False, timeout: int = 60) -> requests.Response:
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, headers=UA, timeout=timeout, stream=stream)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001 — retry anything transient
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"GET failed after {RETRIES} tries: {url} ({last})")


def sha256_bytes(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self.existing: set[str] = set()
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self.existing.add(json.loads(line)["key"])
                    except Exception:  # noqa: BLE001
                        pass

    def add(self, rec: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        self.existing.add(rec["key"])


# --------------------------------------------------------------------------- #
# Gutenberg
# --------------------------------------------------------------------------- #
def fetch_gutenberg(out: Path, man: Manifest, langs: list[str], max_books: int,
                    delay_s: float = 0.12) -> int:
    src = get_source("gutenberg")
    log(f"[gutenberg] catalog: {src.url}")
    rows = list(csv.DictReader(io.StringIO(get(src.url).text)))
    lang_set = set(langs)
    picked = [
        r for r in rows
        if (r.get("Language") or "").lower() in lang_set
        and (r.get("Type") or "Text").lower() == "text"
        and r.get("Text#")
    ]
    # prefer plain .txt over html; keep catalog order (roughly by id)
    picked.sort(key=lambda r: (".txt" not in (r.get("Filetype") or "txt"), r["Text#"]))
    picked = picked[:max_books]
    log(f"[gutenberg] picked {len(picked)} books (langs={sorted(lang_set)})")

    n = 0
    for i, r in enumerate(picked):
        pg = r["Text#"]
        lang = (r.get("Language") or "en").lower()
        key = f"gutenberg/{pg}"
        if key in man.existing:
            continue
        url = f"https://www.gutenberg.org/cache/epub/{pg}/pg{pg}.txt"
        try:
            data = get(url).content
        except Exception as e:  # noqa: BLE001 — skip individual books
            log(f"[gutenberg] skip {pg}: {e}")
            time.sleep(delay_s)
            continue
        # UTF-8 with BOM tolerance
        text = data.decode("utf-8-sig", errors="replace")
        if len(text) < 1000:
            log(f"[gutenberg] skip {pg}: too short ({len(text)} chars)")
            time.sleep(delay_s)
            continue
        rel = f"gutenberg/{lang}/pg{pg}.txt"
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        man.add({
            "key": key,
            "source_id": "gutenberg",
            "id": pg,
            "lang": lang,
            "path": rel,
            "url": url,
            "title": r.get("Title") or "",
            "author": r.get("Author") or "",
            "license": r.get("License") or "gutenberg-pg-terms",
            "bytes": len(data),
            "sha256": sha256_bytes(data),
            "fetched_at": time.time(),
        })
        n += 1
        if (i + 1) % 100 == 0:
            log(f"[gutenberg] {i + 1}/{len(picked)} ({n} new)")
        time.sleep(delay_s)
    log(f"[gutenberg] done: {n} new books")
    return n


# --------------------------------------------------------------------------- #
# Wikipedia (streaming dump prefix)
# --------------------------------------------------------------------------- #
def _strip_ns(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def fetch_wikipedia(out: Path, man: Manifest, wiki_pages: dict[str, int]) -> int:
    src = get_source("wikipedia")
    total = 0
    for wiki, cap in wiki_pages.items():
        key_prefix = f"wikipedia/{wiki}"
        if sum(1 for k in man.existing if k.startswith(key_prefix)) >= cap:
            log(f"[wikipedia/{wiki}] already have {cap} pages — skip")
            continue
        url = f"{src.url.rstrip('/')}/{wiki}/latest/{wiki}-pages-articles.xml.bz2"
        log(f"[wikipedia/{wiki}] streaming {url} (cap {cap} pages)")
        try:
            resp = get(url, stream=True, timeout=120)
        except Exception as e:  # noqa: BLE001
            log(f"[wikipedia/{wiki}] dump unavailable: {e}")
            continue
        lang = wiki[: -len("wiki")] if wiki.endswith("wiki") else wiki
        n_pages = 0
        buf = io.BytesIO()
        dec = bz2.BZ2Decompressor()
        try:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                buf.write(dec.decompress(chunk))
                n_pages = _parse_wiki_buffer(buf, out, man, wiki, lang, n_pages, cap)
                if n_pages >= cap:
                    break
            if n_pages < cap:
                n_pages = _parse_wiki_buffer(buf, out, man, wiki, lang, n_pages, cap,
                                             final=True)
        finally:
            resp.close()
        log(f"[wikipedia/{wiki}] extracted {n_pages} pages")
        total += n_pages
    return total


def _parse_wiki_buffer(buf: io.BytesIO, out: Path, man: Manifest, wiki: str,
                       lang: str, n_pages: int, cap: int, final: bool = False) -> int:
    """Pull complete <page> elements out of `buf`, consume them, keep remainder."""
    data = buf.getvalue()
    start_tag = b"<page>"
    end_tag = b"</page>"
    consumed = 0
    pos = 0
    while n_pages < cap:
        s = data.find(start_tag, pos)
        if s < 0:
            break
        e = data.find(end_tag, s)
        if e < 0:
            if not final:
                break  # incomplete page — wait for more chunks
            e = data.rfind(end_tag)
            if e < 0:
                break
        e += len(end_tag)
        chunk = data[s:e]
        pos = e
        consumed = e
        n_pages += _handle_wiki_page(chunk, out, man, wiki, lang, n_pages, cap)
        if n_pages >= cap:
            break
    if consumed:
        buf.seek(0)
        rest = buf.getvalue()[consumed:]
        buf.truncate(0)
        buf.write(rest)
    return n_pages


def _handle_wiki_page(chunk: bytes, out: Path, man: Manifest, wiki: str,
                      lang: str, n_pages: int, cap: int) -> int:
    try:
        elem = ET.fromstring(chunk)
    except ET.ParseError:
        return 0
    ns = 0
    title = ""
    text = ""
    page_id = ""
    for child in elem:
        tag = _strip_ns(child.tag)
        if tag == "ns":
            ns = int((child.text or "0").strip() or 0)
        elif tag == "title":
            title = child.text or ""
        elif tag == "pageid":
            page_id = (child.text or "").strip()
        elif tag == "revision":
            for rc in child:
                if _strip_ns(rc.tag) == "text":
                    text = rc.text or ""
    if ns != 0 or not text or len(text) < 400:
        return 0
    key = f"wikipedia/{wiki}/{page_id or title}"
    if key in man.existing:
        return 0
    rel = f"wikipedia/{lang}/{wiki}-{page_id or abs(hash(title)) % 10**9}.txt"
    path = out / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = f"{title}\n\n{text}".encode("utf-8")
    path.write_bytes(payload)
    man.add({
        "key": key,
        "source_id": "wikipedia",
        "id": page_id or title,
        "lang": lang,
        "path": rel,
        "url": f"https://{wiki}.wiki/wiki/{title.replace(' ', '_')}",
        "title": title,
        "author": "",
        "license": "CC-BY-SA-4.0",
        "bytes": len(payload),
        "sha256": sha256_bytes(payload),
        "fetched_at": time.time(),
    })
    return 1


# --------------------------------------------------------------------------- #
def parse_wiki_pages(spec: str) -> dict[str, int]:
    """'ne:4000,hi:8000' → {'ne': 4000, 'hi': 8000}"""
    out: dict[str, int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        w, _, n = part.partition(":")
        out[w.strip()] = int(n)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", default="gutenberg,wikipedia")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--langs", default="en,fr,de,es,hi,ne",
                    help="gutenberg languages")
    ap.add_argument("--max-books", type=int, default=2500)
    ap.add_argument("--wiki-pages", default="ne:4000,hi:6000,en:12000",
                    help="wiki:pagecap,... (streaming early-stop)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    man = Manifest(out / "fetch_manifest.jsonl")
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    stats: dict[str, int] = {}

    # refuse anything blocked BEFORE any network I/O
    for s in sources:
        get_source(s)

    if "gutenberg" in sources:
        stats["gutenberg"] = fetch_gutenberg(
            out, man, args.langs.split(","), args.max_books
        )
    if "wikipedia" in sources:
        stats["wikipedia"] = fetch_wikipedia(out, man, parse_wiki_pages(args.wiki_pages))

    log(f"[fetch] summary: {stats}")
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
