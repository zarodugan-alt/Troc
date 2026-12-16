#!/usr/bin/env python3
"""Needle-in-haystack for a base model — perplexity edition (no generation).

A fact sentence is spliced into a held-out haystack at a given depth; we
measure the mean NLL of the FACT tokens with vs without the surrounding
context:

    recovery(depth) = nll_control - nll_context

control = the fact alone; context = the fact at depth. recovery > 0 means the
context made the fact more predictable (model "noticed" it). The recall rate
is the fraction of depths with recovery above --threshold (default 0.0),
gated at >90% at the trained depth (evals/README).

Usage:
  python evals/needle.py --data data/corpus --ckpt-root /kaggle/working/checkpoints \
      --needle "The access code is 7341." --depths 0.1,0.5,0.9
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# --------------------------------------------------------------------------- #
# pure placement logic (unit-tested without torch)
# --------------------------------------------------------------------------- #
def insert_needle(haystack: list[int], needle: list[int], depth: float,
                  seq_len: int) -> tuple[list[int], int, int]:
    """Splice needle into haystack so the full window is ≤ seq_len.

    Returns (window, span_start, span_end) — span covers the needle tokens
    inside window. depth 0.0 → needle at the very start; 1.0 → at the end.
    The window is the seq_len-sized slice of haystack around the insertion.
    """
    if not 0.0 <= depth <= 1.0:
        raise ValueError(f"depth must be in [0,1], got {depth}")
    if len(needle) > seq_len:
        raise ValueError(f"needle ({len(needle)} tok) longer than seq ({seq_len})")
    room = seq_len - len(needle)
    pos = int(round(depth * room))            # position of needle in the window
    # window context: take `room` haystack tokens split around pos
    left = min(pos, len(haystack))
    right = min(len(haystack) - left, room - left)
    # pad haystack if it's shorter than the window
    window = list(haystack[:left])
    if len(window) < left:
        window += [0] * (left - len(window))
    span_start = len(window)
    window += list(needle)
    span_end = len(window)
    tail = list(haystack[left:left + right])
    if len(tail) < right:
        tail += [0] * (right - len(tail))
    window += tail
    if len(window) < seq_len:
        window += [0] * (seq_len - len(window))
    window = window[:seq_len]
    # safety: needle may have been clipped if haystack padding math went long
    if span_end > seq_len:
        span_start = seq_len - len(needle)
        span_end = seq_len
        window[span_start:span_end] = list(needle)
    return window, span_start, span_end


def recovery(control_nll: float, context_nll: float) -> float:
    """Positive → context made the fact more predictable."""
    return control_nll - context_nll


def recall_rate(recoveries: list[float], threshold: float = 0.0) -> float:
    if not recoveries:
        return 0.0
    return sum(1 for r in recoveries if r > threshold) / len(recoveries)


# --------------------------------------------------------------------------- #
# model scoring
# --------------------------------------------------------------------------- #
def _span_nll(model, ids: list[int], span: tuple[int, int], device: str,
              batch_pad: int = 0) -> float:
    """Mean NLL (nats/token) of predicting ids[span] from the left context."""
    import torch

    x = torch.tensor([ids], dtype=torch.long, device=device)
    s, e = span
    if s == 0:
        # no left context: condition on a single BOS-ish start token (id 1)
        x = torch.tensor([[1] + ids], dtype=torch.long, device=device)
        s, e = s + 1, e + 1
    with torch.no_grad():
        logits = model(x, targets=x)["logits"]     # aligned contract
    # label for position j is ids[j+1]; needle tokens are x[s..e)
    # predictions come from positions s-1 .. e-2
    pred = logits[0, s - 1: e - 1]                 # (n, V)
    tgt = x[0, s: e]                               # (n,)
    nll = torch.nn.functional.cross_entropy(pred, tgt, reduction="mean")
    return float(nll)


def score_needle(model, window: list[int], span: tuple[int, int],
                 control_ids: list[int], device: str) -> dict:
    ctx = _span_nll(model, window, span, device)
    # control: needle with minimal context (BOS + needle)
    ctrl = _span_nll(model, control_ids, (0, len(control_ids)), device)
    return {"context_nll": round(ctx, 5), "control_nll": round(ctrl, 5),
            "recovery": round(recovery(ctrl, ctx), 5)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-root", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--needle", required=True, help="fact sentence")
    ap.add_argument("--depths", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import numpy as np
    import torch

    from evals.ppl import load_model  # reuse checkpoint loading

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")

    if args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
    else:
        from troc.checkpoint import recover
        got = recover(Path(args.ckpt_root or ""))
        if got is None:
            print("::error::no checkpoint found", file=sys.stderr)
            return 2
        ckpt_dir, _ = got
    model, cfg, _ = load_model(ckpt_dir, device)

    # tokenizer for the needle + haystack source from eval shards
    tok_path = Path(args.data) / "tokenizer.model"
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(tok_path))
    needle_ids = sp.encode(args.needle, out_type=int)

    man = json.loads((Path(args.data) / "eval" / "manifest.json").read_text())
    entry = next((e for e in man["shards"] if e["lang"] == "en"),
                 man["shards"][0])
    shard = sorted((Path(args.data) / "eval" / entry["shards_dir"]).glob("*.bin"))[0]
    hay = np.memmap(shard, dtype=np.dtype(man["dtype"]), mode="r")

    depths = [float(d) for d in args.depths.split(",")]
    results, recovs = [], []
    for depth in depths:
        start = int(depth * max(0, len(hay) - args.seq))
        haystack = hay[start: start + args.seq * 2].astype("int64").tolist()
        window, s, e = insert_needle(haystack, needle_ids, depth, args.seq)
        r = score_needle(model, window, (s, e), needle_ids, device)
        r["depth"] = depth
        results.append(r)
        recovs.append(r["recovery"])

    rate = recall_rate(recovs, args.threshold)
    report = {"checkpoint": str(ckpt_dir), "needle": args.needle,
              "seq": args.seq, "depths": results,
              "recall_rate": round(rate, 3), "threshold": args.threshold,
              "gate_90": rate > 0.9}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    print("NEEDLE_JSON:" + json.dumps(
        {"recall_rate": rate, "gate_90": rate > 0.9,
         "recoveries": recovs}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
