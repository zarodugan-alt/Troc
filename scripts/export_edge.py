#!/usr/bin/env python3
"""Export a TROC checkpoint (or a smoke init) to phone-ready ONNX.

usage:
  python3 scripts/export_edge.py --ckpt artifacts/checkpoints/ckpt-000002000 \
      --out edge/ [--seq 2048] [--no-int8] [--no-check]
  python3 scripts/export_edge.py --init --out /tmp/edge_smoke   # pipeline test

Outputs edge/{troc_edge.onnx, troc_edge.int8.onnx, edge_meta.json}.
Float graph = reference; int8 = the artifact to ship to an 8 GB phone
(~265 MB for TROC-S). Phone side: ONNX Runtime Mobile, ids offset by
RESERVED, decode with the corpus tokenizer.model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", type=Path, help="checkpoint dir (state.pt+config)")
    src.add_argument("--init", action="store_true",
                     help="random-init model (pipeline smoke test)")
    ap.add_argument("--arch", choices=("tiny", "troc_s"), default="tiny",
                    help="architecture for --init (default: tiny)")
    ap.add_argument("--out", type=Path, default=Path("edge"))
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--no-int8", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    from troc.export import export_edge

    if args.init:
        from troc.model import TROCTiny, tiny_config, troc_s_config

        if args.arch == "troc_s":
            cfg = troc_s_config(vocab_size=32768 + 256)
        else:
            cfg = tiny_config(vocab_size=600)
        cfg.validate()
        model = TROCTiny(cfg)
    else:
        from troc.export import load_from_ckpt

        model, cfg = load_from_ckpt(args.ckpt)

    stats = export_edge(model, cfg, args.out, seq=args.seq, batch=args.batch,
                        int8=not args.no_int8, check=not args.no_check)
    print("EDGE_JSON:" + json.dumps(stats, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
