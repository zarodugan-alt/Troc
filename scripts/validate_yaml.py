#!/usr/bin/env python3
"""Parse every YAML file in the repo — fails on syntax errors.

Used by CI so a broken workflow/schema can never merge.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}


def main() -> int:
    bad = 0
    files = 0
    for path in sorted(ROOT.rglob("*.y*ml")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        files += 1
        try:
            yaml.safe_load(path.read_text())
        except Exception as exc:  # noqa: BLE001 — report and fail
            bad += 1
            print(f"FAIL {path.relative_to(ROOT)}: {exc}")
    print(f"checked {files} YAML files, {bad} bad")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
