#!/usr/bin/env python3
"""Per-language held-out perplexity for a TROC checkpoint.

Reads `eval/manifest.json` (the post-dedup held-out split emitted by
build_corpus.py --eval-frac) and scores the newest checkpoint from the
checkpoint-root protocol (troc.checkpoint.recover). Eval shards never appear
in pack_manifest.json, so these tokens cannot have been trained on.

Usage:
  python evals/ppl.py --data data/corpus --ckpt-root /kaggle/working/checkpoints
  python evals/ppl.py --data data/corpus --checkpoint /path/to/ckpt-0000100

Output: JSON report on stdout (and to --out if given):
  {"per_lang": {"en": {"tokens": N, "ppl": X}, ...}, "micro_ppl": X, ...}
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_model(ckpt_dir: Path, device: str):
    import torch

    from troc.checkpoint import load_state
    from troc.config import ModelConfig
    from troc.model import TROCTiny

    state = load_state(ckpt_dir, map_location="cpu")
    cfg = ModelConfig(**state["config"])
    cfg.validate()
    model = TROCTiny(cfg)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    meta = state.get("meta", {})
    return model, cfg, meta


def iter_windows(arr, seq: int, batch: int = 8):
    """Non-overlapping (x) windows of length seq; x doubles as aligned targets."""
    import numpy as np

    n = (len(arr) // seq) * seq
    if n < seq:
        return
    blocks = arr[:n].reshape(-1, seq)
    for i in range(0, len(blocks), batch):
        yield np.asarray(blocks[i: i + batch])


def eval_shards(model, cfg, shard_paths, dtype: str, seq: int, device: str,
                max_tokens: int) -> dict:
    import numpy as np
    import torch

    total_nll, total_tok = 0.0, 0
    with torch.no_grad():
        for path in shard_paths:
            if total_tok >= max_tokens:
                break
            arr = np.memmap(path, dtype=np.dtype(dtype), mode="r")
            for batch_np in iter_windows(arr, seq):
                if total_tok >= max_tokens:
                    break
                x = torch.from_numpy(batch_np.astype("int64")).to(device)
                out = model(x, targets=x)
                # model shifts internally: labels = B*(seq-1) positions
                n_tok = x.shape[0] * (seq - 1)
                total_nll += float(out["loss"]) * n_tok
                total_tok += n_tok
    if total_tok == 0:
        return {"tokens": 0, "nll": None, "ppl": None}
    nll_per_tok = total_nll / total_tok
    return {"tokens": total_tok, "nll": round(nll_per_tok, 5),
            "ppl": round(math.exp(min(nll_per_tok, 50.0)), 3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True,
                    help="corpus dir containing eval/manifest.json")
    ap.add_argument("--ckpt-root", default=None,
                    help="checkpoints root (recover protocol)")
    ap.add_argument("--checkpoint", default=None,
                    help="direct checkpoint dir (overrides --ckpt-root)")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--max-tokens-per-lang", type=int, default=300_000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # resolve checkpoint
    ckpt_dir = None
    step = None
    if args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
    elif args.ckpt_root:
        from troc.checkpoint import recover

        got = recover(Path(args.ckpt_root))
        if got is None:
            print(f"::error::no checkpoint under {args.ckpt_root}", file=sys.stderr)
            return 2
        ckpt_dir, meta = got
        step = meta.step
    else:
        ap.error("need --ckpt-root or --checkpoint")

    model, cfg, _ = load_model(ckpt_dir, device)
    if step is None:
        step = int(ckpt_dir.name.split("-")[-1]) if "-" in ckpt_dir.name else None

    eval_manifest_path = Path(args.data) / "eval" / "manifest.json"
    if not eval_manifest_path.is_file():
        print(f"::error::{eval_manifest_path} missing — rebuild corpus with "
              "--eval-frac > 0", file=sys.stderr)
        return 2
    man = json.loads(eval_manifest_path.read_text())

    if int(cfg.vocab_size) != int(man["vocab_size"]):
        print(f"::error::vocab mismatch: ckpt {cfg.vocab_size} vs eval "
              f"shards {man['vocab_size']}", file=sys.stderr)
        return 2

    per_lang = {}
    nll_sum, tok_sum = 0.0, 0
    for entry in man["shards"]:
        base = Path(args.data) / "eval"
        shard_dir = base / entry["shards_dir"]
        paths = sorted(shard_dir.glob("*.bin"))
        res = eval_shards(model, cfg, paths, man["dtype"], args.seq, device,
                          args.max_tokens_per_lang)
        per_lang[entry["lang"]] = res
        if res["tokens"]:
            nll_sum += res["nll"] * res["tokens"]
            tok_sum += res["tokens"]

    micro = None
    if tok_sum:
        micro = round(math.exp(min(nll_sum / tok_sum, 50.0)), 3)

    report = {
        "checkpoint": str(ckpt_dir),
        "step": step,
        "device": device,
        "seq": args.seq,
        "micro_ppl": micro,
        "per_lang": per_lang,
        "eval_tokens_total": tok_sum,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    # one-line summary for workflow annotations
    lang_brief = " ".join(
        f"{k}={v['ppl']}" for k, v in sorted(per_lang.items()) if v["ppl"])
    print(f"EVAL_PPL_JSON:" + json.dumps(
        {"micro": micro, "step": step, "langs": lang_brief},
        separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
