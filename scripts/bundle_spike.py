#!/usr/bin/env python3
"""Flatten troc.config + troc.checkpoint + troc.model + an entry script into
ONE file.

Why: `kaggle kernels push` uploads only the single `code_file` body
(ApiSaveKernelRequest.text) — directories like troc/ never reach the kernel,
which caused `ModuleNotFoundError: No module named 'troc'` on Kaggle.

Usage: bundle_spike.py <entry.py> <out.py>
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

FUTURE = "from __future__ import annotations"

STRIP_PATTERNS = [
    r"from __future__ import annotations",
    r"from \.[\w.]+ import \(.*?\)",
    r"from \.[\w.]+ import [^\n]+",
    r"from troc\.[\w.]+ import \(.*?\)",
    r"from troc\.[\w.]+ import [^\n]+",
    r"import troc(\.[\w.]+)?",
]

CHUNKS = [
    "troc/config.py",
    "troc/checkpoint.py",
    "troc/model.py",
    "troc/backbone.py",   # after model.py — imports Attention/Block from it
    "troc/export.py",     # edge export (session-end ONNX artifact)
]


def strip(src: str) -> str:
    for p in STRIP_PATTERNS:
        src = re.sub(p, "", src, flags=re.S)
    return src


def main() -> None:
    entry_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    root = Path(__file__).resolve().parent.parent

    # allocator env must exist before the first CUDA allocation; the entry
    # script runs after the torch-importing chunks, so set it in the prelude
    parts = [FUTURE,
             'import os as _os',
             '_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", '
             '"expandable_segments:True")',
             ""]
    for rel in CHUNKS:
        parts.append(strip((root / rel).read_text(encoding="utf-8")))
        parts.append("")
    parts.append(strip(entry_path.read_text(encoding="utf-8")))
    text = "\n".join(parts) + "\n"

    tree = ast.parse(text)  # fail loudly on any flatten mistake
    names: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = names.get(node.name, 0) + 1
    dups = [n for n, c in names.items() if c > 1]
    if dups:
        raise SystemExit(f"flatten produced duplicate top-level names: {dups}")

    out_path.write_text(text, encoding="utf-8")
    print(f"bundled {entry_path.name} + {len(CHUNKS)} troc modules → "
          f"{out_path} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
