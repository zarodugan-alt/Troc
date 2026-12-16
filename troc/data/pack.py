"""SentencePiece training + fixed-length sequence packing (ARCH §7).

Pipeline position: clean → dedup → LID → quality → **train tokenizer (this
module)** → fertility gate → encode + pack → versioned Kaggle Dataset.

Design notes:
  * Learned subword ids are OFFSET by RESERVED so the frozen reserved layout
    (EOS_ID=1, language range, …) never collides with tokenizer ids.
  * Shards are raw little-endian uint16 (vocab ≤ 65 535) / uint32 arrays of
    token ids, one manifest (JSON, atomic) describing dtype + per-shard sha256.
  * Packing concatenates documents separated by EOS_ID and cuts at a fixed
    token count — no padding waste (§7: chunk processing, not one-by-one).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import sentencepiece as spm

from ..checkpoint import atomic_write_json
from ..config import EOS_ID, RESERVED


def train_tokenizer(
    texts: Iterable[str],
    model_prefix: str | Path,
    vocab_size: int = 32000,
    character_coverage: float = 0.9995,
) -> Path:
    """Train a unigram SentencePiece model on `texts`; return the .model path.

    unk_id=0 (bos/eos/pad disabled): tokenizer ids are remapped to model ids
    by adding RESERVED at encode time, so the reserved layout stays frozen.
    """
    model_prefix = Path(model_prefix)
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        for t in texts:
            if t:
                # SP treats a line as one sentence and skips >max_sentence_length
                # lines — split long docs at word boundaries instead.
                t = t.replace("\n", " ")
                while len(t) > 3000:
                    cut = t.rfind(" ", 0, 3000)
                    if cut < 1500:
                        cut = 3000
                    f.write(t[:cut] + "\n")
                    t = t[cut:].lstrip()
                if t:
                    f.write(t + "\n")
        sample_path = f.name
    try:
        spm.SentencePieceTrainer.train(
            input=sample_path,
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="unigram",
            character_coverage=character_coverage,
            unk_id=0,
            unk_piece="<unk>",
            bos_id=-1,
            eos_id=-1,
            pad_id=-1,
            hard_vocab_limit=False,
            shuffle_input_sentence=True,
            input_sentence_size=200_000,
            max_sentence_length=8192,
            num_threads=os.cpu_count() or 4,
        )
    finally:
        os.unlink(sample_path)
    return model_prefix.with_suffix(".model")


def load_tokenizer(model_path: str | Path) -> spm.SentencePieceProcessor:
    sp = spm.SentencePieceProcessor()
    sp.load(str(model_path))
    return sp


def encode_doc(sp: spm.SentencePieceProcessor, text: str) -> list[int]:
    """Tokenize one document → model ids (offset by RESERVED) + EOS."""
    ids = sp.encode(text, out_type=int)
    return [i + RESERVED for i in ids] + [EOS_ID]


def vocab_size_for(sp: spm.SentencePieceProcessor) -> int:
    """Model vocab_size covering reserved rows + every learned piece."""
    return RESERVED + sp.get_piece_size()


def pack_sequences(
    seqs: Iterable[Sequence[int]],
    out_dir: str | Path,
    vocab_size: int,
    shard_tokens: int = 1 << 20,
    prefix: str = "shard",
) -> dict:
    """Stream token sequences into fixed-size binary shards + manifest.

    Returns the manifest dict (also written atomically to pack_manifest.json).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if vocab_size <= 65535 else np.uint32

    shards: list[dict] = []
    buf: list[np.ndarray] = []
    buf_tokens = 0
    idx = 0

    def flush() -> None:
        nonlocal buf, buf_tokens, idx
        if not buf:
            return
        arr = np.concatenate(buf).astype(dtype, copy=False)
        name = f"{prefix}-{idx:05d}.bin"
        path = out_dir / name
        tmp = path.with_suffix(".bin.tmp")
        arr.tofile(tmp)
        os.replace(tmp, path)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        shards.append(
            {
                "shard_id": f"{prefix}-{idx:05d}",
                "path": name,
                "tokens": int(arr.size),
                "bytes": path.stat().st_size,
                "sha256": "sha256:" + h.hexdigest(),
                "created_at": time.time(),
            }
        )
        idx += 1
        buf, buf_tokens = [], 0

    for seq in seqs:
        if not seq:
            continue
        a = np.asarray(seq, dtype=np.int64)
        buf.append(a)
        buf_tokens += a.size
        if buf_tokens >= shard_tokens:
            flush()
    flush()

    manifest = {
        "dtype": str(np.dtype(dtype)),
        "vocab_size": vocab_size,
        "eos_id": EOS_ID,
        "reserved": RESERVED,
        "shard_tokens_target": shard_tokens,
        "total_tokens": sum(s["tokens"] for s in shards),
        "num_shards": len(shards),
        "shards": shards,
    }
    atomic_write_json(out_dir.parent / "pack_manifest.json", manifest)
    return manifest


def load_shard(path: str | Path, dtype: str = "uint16") -> np.ndarray:
    """Read a packed shard fully into memory (shards are ≤ ~2M tokens)."""
    return np.fromfile(path, dtype=np.dtype(dtype))


def iter_shard_tokens(
    shards_dir: str | Path, manifest: dict, seed: int = 0
) -> Iterator[int]:
    """Deterministic token stream over all shards (for stats/tests)."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(manifest["shards"]))
    rng.shuffle(order)
    for i in order:
        meta = manifest["shards"][i]
        arr = load_shard(Path(shards_dir) / meta["path"], manifest["dtype"])
        yield from arr.tolist()


def corpus_stats(manifest: dict) -> dict:
    return {
        "num_shards": manifest["num_shards"],
        "total_tokens": manifest["total_tokens"],
        "vocab_size": manifest["vocab_size"],
        "dtype": manifest["dtype"],
        "tokens_per_shard_avg": (
            manifest["total_tokens"] // manifest["num_shards"]
            if manifest["num_shards"]
            else 0
        ),
    }
