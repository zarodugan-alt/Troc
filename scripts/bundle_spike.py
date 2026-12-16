#!/usr/bin/env python3
"""Flatten troc.config + troc.model + a spike script into ONE file.

Why: `kaggle kernels push` uploads only the single `code_file` body
(ApiSaveKernelRequest.text) — directories like troc/ never reach the kernel,
which caused `ModuleNotFoundError: No module named 'troc'` on Kaggle.

Usage: bundle_spike.py <spike.py> <out.py>
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

FUTURE = "from __future__ import annotations"

STRIP = [
    r"from __future__ ",
    r"from \.config import ",
    r"from troc\.(model|config|checkpoint|modules) import ",
]


def strip(src: str) -> str:
    return "\n".join(
        line for line in src.splitlines() if not any(re.match(p, line) for p in STRIP)
    )


def main() -> None:
    spike_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    root = Path(__file__).resolve().parent.parent

    cfg = strip((root / "troc" / "config.py").read_text(encoding="utf-8"))
    mdl = strip((root / "troc" / "model.py").read_text(encoding="utf-8"))
    spk = strip(spike_path.read_text(encoding="utf-8"))

    text = f"{FUTURE}\n\n{cfg}\n\n{mdl}\n\n{spk}\n"
    ast.parse(text)  # fail loudly on any flatten mistake
    out_path.write_text(text, encoding="utf-8")
    print(f"bundled {spike_path} + troc → {out_path} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
