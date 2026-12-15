"""Shard writing + license manifest (ARCH §7, §13-C5).

Every shard carries: source_id, license, lang, sha256. The manifest is
append-only JSONL (atomic appends) and is verifiable at any time — a corrupt
or silently modified shard fails `verify_manifest`.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

from ..checkpoint import atomic_write_bytes, atomic_write_json


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def write_shard(
    out_dir: str | Path,
    shard_id: str,
    records: Iterable[dict[str, Any]],
    source_id: str,
    license: str,
) -> dict[str, Any]:
    """Write `shard_id.jsonl` + return its manifest entry.

    Each record must carry at least {"text": str, "lang": str}. Records that
    lack a license inherit the shard license (source-level license).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{shard_id}.jsonl"

    n = 0
    buf = []
    for rec in records:
        if "text" not in rec or "lang" not in rec:
            raise ValueError(f"record missing text/lang in shard {shard_id}")
        rec.setdefault("source_id", source_id)
        rec.setdefault("license", license)
        buf.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))
        n += 1
    atomic_write_bytes(path, ("\n".join(buf) + ("\n" if buf else "")).encode())

    entry = {
        "shard_id": shard_id,
        "path": str(path.name),
        "sha256": _sha256_file(path),
        "records": n,
        "bytes": path.stat().st_size,
        "source_id": source_id,
        "license": license,
        "created_at": time.time(),
    }
    return entry


def append_manifest(manifest_path: str | Path, entries: list[dict[str, Any]]) -> None:
    """Append entries to manifest.jsonl atomically (rewrite whole file —
    manifests are small; this keeps crash-safety without file locks)."""
    mpath = Path(manifest_path)
    existing: list[dict[str, Any]] = []
    if mpath.is_file():
        existing = [json.loads(l) for l in mpath.read_text().splitlines() if l.strip()]
    seen = {e["shard_id"] for e in existing}
    for e in entries:
        if e["shard_id"] in seen:
            raise ValueError(f"duplicate shard_id in manifest: {e['shard_id']}")
        seen.add(e["shard_id"])
    existing.extend(entries)
    atomic_write_bytes(mpath, ("\n".join(json.dumps(e, sort_keys=True) for e in existing) + "\n").encode())


def verify_manifest(manifest_path: str | Path, shards_dir: str | Path) -> list[str]:
    """Re-hash every shard; return problems (empty = all intact)."""
    mpath = Path(manifest_path)
    sdir = Path(shards_dir)
    problems: list[str] = []
    if not mpath.is_file():
        return [f"manifest missing: {mpath}"]
    entries = [json.loads(l) for l in mpath.read_text().splitlines() if l.strip()]
    if not entries:
        problems.append("manifest is empty")
    for e in entries:
        p = sdir / e["path"]
        if not p.is_file():
            problems.append(f"{e['shard_id']}: file missing ({e['path']})")
            continue
        if _sha256_file(p) != e["sha256"]:
            problems.append(f"{e['shard_id']}: sha256 mismatch (corrupt or tampered)")
        if p.stat().st_size != e["bytes"]:
            problems.append(f"{e['shard_id']}: size mismatch")
    return problems
