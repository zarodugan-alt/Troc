#!/usr/bin/env bash
# Push a kernel to Kaggle: scripts/kaggle_push.sh [kernel-dir]
# Requires KAGGLE_USERNAME + KAGGLE_KEY in env (or ~/.kaggle/kaggle.json).
set -euo pipefail

DIR="${1:-kernels/train}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ -z "${KAGGLE_KEY:-}" ] && [ ! -f "${HOME}/.kaggle/kaggle.json" ]; then
  echo "ERROR: KAGGLE_USERNAME/KAGGLE_KEY not set and no ~/.kaggle/kaggle.json (docs/SECRETS.md)" >&2
  exit 1
fi

cd "$REPO_ROOT"
echo "Pushing kernel from ${DIR}…"
kaggle kernels push -p "$DIR"
echo "Pushed. Run with: kaggle kernels run -p $DIR -w -v"  # -w waits, -v versioned
