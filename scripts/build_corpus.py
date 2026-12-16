#!/usr/bin/env python3
"""Build corpus v1 from data/raw → data/corpus (ARCH §7 steps 3–10).

  raw fetch manifest
    → load + source-specific strip (gutenberg header / wikitext)
    → normalize → quality filter
    → near-dup removal (dedup BEFORE any split)
    → group by language
    → train SentencePiece on a sample
    → fertility gate per language
    → encode + pack to fixed-length binary shards
    → license manifest + reports + pack manifest

Outputs data/corpus/ ready for `kaggle datasets create` (the workflow adds
dataset-metadata.json with the real owner slug).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from troc.data.clean import (  # noqa: E402
    is_junk,
    normalize_text,
    strip_gutenberg,
    strip_wikitext,
)
from troc.data.dedup import near_dup_groups  # noqa: E402
from troc.data.fertility import fertility_gate, fertility_report  # noqa: E402
from troc.data.pack import (  # noqa: E402
    corpus_stats,
    encode_doc,
    load_tokenizer,
    pack_sequences,
    train_tokenizer,
    vocab_size_for,
)
from troc.data.split import held_out_split  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def load_docs(raw_dir: Path) -> list[dict]:
    man = raw_dir / "fetch_manifest.jsonl"
    if not man.is_file():
        raise SystemExit(f"missing {man} — run fetch_data.py first")
    docs = []
    for line in man.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        path = raw_dir / rec["path"]
        if not path.is_file():
            continue
        rec["_path"] = path
        docs.append(rec)
    return docs


def to_clean_text(rec: dict) -> str:
    text = rec["_path"].read_text(encoding="utf-8", errors="replace")
    if rec["source_id"] == "gutenberg":
        text = strip_gutenberg(text)
    elif rec["source_id"] == "wikipedia":
        text = strip_wikitext(text)
    return normalize_text(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--tokenizer-sample", type=int, default=60000,
                    help="max docs sampled for SP training")
    ap.add_argument("--dedup-threshold", type=float, default=0.8)
    ap.add_argument("--shard-tokens", type=int, default=1 << 20)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-docs", type=int, default=0, help="0 = no cap")
    ap.add_argument("--fertility-max-cpt", type=float, default=6.0)
    ap.add_argument("--eval-frac", type=float, default=0.01,
                    help="per-language held-out fraction for eval/ shards")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    raw_dir, out_dir = Path(args.raw), Path(args.out)
    shards_dir = out_dir / "shards"
    reports = out_dir / "reports"
    for d in (out_dir, shards_dir, reports):
        d.mkdir(parents=True, exist_ok=True)

    # ---- load + clean ------------------------------------------------------ #
    docs = load_docs(raw_dir)
    log(f"[build] {len(docs)} raw documents")
    cleaned: list[dict] = []
    junk = 0
    for rec in docs:
        text = to_clean_text(rec)
        if is_junk(text):
            junk += 1
            continue
        cleaned.append({**rec, "_text": text})
    log(f"[build] clean: kept {len(cleaned)}, junk-dropped {junk}")

    # ---- dedup (before any split) ----------------------------------------- #
    # near-dup detection runs on a prefix: full books are huge and near-dups
    # (same text, different source/mirror) announce themselves early.
    samples = [c["_text"][:30_000] for c in cleaned]
    groups = near_dup_groups(samples, threshold=args.dedup_threshold)
    drop_idx: set[int] = set()
    for group in groups:
        for i in group[1:]:
            drop_idx.add(i)
    deduped = [c for i, c in enumerate(cleaned) if i not in drop_idx]
    log(f"[build] dedup: {len(cleaned)} → {len(deduped)} "
        f"({len(drop_idx)} near-dups dropped)")

    # ---- language grouping + deterministic shuffle ------------------------- #
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for d in deduped:
        by_lang[d.get("lang") or "und"].append(d)
    for lang in by_lang:
        by_lang[lang].sort(key=lambda r: r["key"])
    all_docs = [d for lang in sorted(by_lang) for d in by_lang[lang]]
    rng.shuffle(all_docs)
    if args.max_docs:
        all_docs = all_docs[: args.max_docs]

    # ---- held-out split (post-dedup, doc-level, hash-stable) --------------- #
    train_docs, eval_docs = held_out_split(
        all_docs, frac=args.eval_frac, seed=args.seed)
    eval_keys = {id(d) for d in eval_docs}
    log(f"[build] split: train={len(train_docs)} eval={len(eval_docs)} "
        f"({args.eval_frac:.1%} target, per-language)")
    log(f"[build] languages: "
        + ", ".join(f"{k}:{len(v)}" for k, v in sorted(by_lang.items())))

    # ---- tokenizer (train split only — eval stays unseen) ------------------ #
    tok_path = out_dir / "tokenizer"
    sample_pool = train_docs if len(train_docs) <= args.tokenizer_sample else (
        rng.sample(train_docs, args.tokenizer_sample)
    )
    log(f"[build] training SentencePiece (vocab≤{args.vocab}, "
        f"sample={len(sample_pool)} docs)")
    train_tokenizer((d["_text"] for d in sample_pool), tok_path,
                    vocab_size=args.vocab)
    sp = load_tokenizer(str(tok_path) + ".model")

    # ---- fertility gate (train split — validates what we learn from) ------- #
    fert_docs: dict[str, list[str]] = defaultdict(list)
    for d in train_docs[:8000]:
        fert_docs[d.get("lang") or "und"].append(d["_text"][:8000])
    report = fertility_report(dict(fert_docs),
                              tokenizer=lambda t: sp.encode(t, out_type=int))
    gate_problems = fertility_gate(report, max_cpt=args.fertility_max_cpt)
    gate_ok = not gate_problems
    (reports / "fertility.json").write_text(
        json.dumps({"report": report, "gate_ok": gate_ok,
                    "problems": gate_problems}, indent=2, ensure_ascii=False))
    log(f"[build] fertility gate: {'PASS' if gate_ok else 'FAIL'} "
        f"{gate_problems or ''}")
    if not gate_ok:
        # still pack (we want the data), but surface loudly for the teacher
        log("::warning::fertility gate FAILED — see reports/fertility.json")

    # ---- encode + pack (TRAIN split only) ---------------------------------- #
    log("[build] encoding + packing shards …")
    def seqs():
        for d in train_docs:
            yield encode_doc(sp, d["_text"])

    manifest = pack_sequences(seqs(), shards_dir, vocab_size_for(sp),
                              shard_tokens=args.shard_tokens)
    stats = corpus_stats(manifest)
    log(f"[build] packed: {stats}")

    # ---- pack EVAL split per language (ignored by the trainer: it reads
    # pack_manifest.json only, so eval tokens can never enter training) ------ #
    eval_summary: dict[str, Any] = {"docs": len(eval_docs), "frac": args.eval_frac,
                                    "langs": {}}
    if eval_docs:
        eval_root = out_dir / "eval"
        by_lang_eval: dict[str, list[dict]] = defaultdict(list)
        for d in eval_docs:
            by_lang_eval[str(d.get("lang") or "und")].append(d)
        eval_manifest_entries = []
        for lang in sorted(by_lang_eval):
            lang_dir = eval_root / lang / "shards"

            def seqs_for(lang=lang):
                for d in by_lang_eval[lang]:
                    yield encode_doc(sp, d["_text"])

            m = pack_sequences(seqs_for(), lang_dir, vocab_size_for(sp),
                               shard_tokens=min(args.shard_tokens, 1 << 18),
                               prefix=f"eval-{lang}")
            eval_manifest_entries.append({
                "lang": lang,
                "manifest": f"{lang}/pack_manifest.json",
                "shards_dir": f"{lang}/shards",
                "tokens": m["total_tokens"],
                "docs": len(by_lang_eval[lang]),
            })
            eval_summary["langs"][lang] = {
                "docs": len(by_lang_eval[lang]), "tokens": m["total_tokens"]}
        from troc.checkpoint import atomic_write_json
        atomic_write_json(eval_root / "manifest.json", {
            "dtype": manifest["dtype"],
            "vocab_size": manifest["vocab_size"],
            "created_at": time.time(),
            "shards": eval_manifest_entries,
            "total_tokens": sum(e["tokens"] for e in eval_manifest_entries),
        })
        log(f"[build] eval packed: {eval_summary['langs']}")
    else:
        log("[build] eval split empty — no eval/ emitted")

    # ---- license manifest (per document) ----------------------------------- #
    lic_path = out_dir / "license_manifest.jsonl"
    with open(lic_path, "w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(json.dumps({
                "key": d["key"], "source_id": d["source_id"], "id": d["id"],
                "lang": d.get("lang"), "url": d.get("url", ""),
                "license": d.get("license", ""), "sha256": d.get("sha256", ""),
                "split": "eval" if id(d) in eval_keys else "train",
            }, ensure_ascii=False, sort_keys=True) + "\n")

    # ---- summary ----------------------------------------------------------- #
    summary = {
        "built_at": time.time(),
        "raw_docs": len(docs),
        "kept_docs": len(all_docs),
        "junk_dropped": junk,
        "near_dup_dropped": len(drop_idx),
        "languages": {k: len(v) for k, v in sorted(by_lang.items())},
        "fertility_gate_ok": gate_ok,
        "eval_split": eval_summary,
        "tokenizer": {"path": "tokenizer.model", "vocab": vocab_size_for(sp)},
        "corpus": stats,
    }
    (out_dir / "corpus_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    log(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
