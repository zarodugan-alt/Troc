#!/usr/bin/env bash
# Local secret presence check — exits nonzero if required env vars are empty.
# NEVER prints values.
set -euo pipefail

missing=0
for name in KAGGLE_USERNAME KAGGLE_KEY; do
  if [ -z "${!name:-}" ]; then
    echo "MISSING: ${name}"
    missing=1
  else
    echo "present: ${name} (value hidden)"
  fi
done

if [ -z "${TEACHER_API_KEY:-}" ]; then
  echo "optional absent: TEACHER_API_KEY (semi-auto teacher mode)"
fi

if [ "$missing" -ne 0 ]; then
  echo "See docs/SECRETS.md"
  exit 1
fi
echo "OK"
