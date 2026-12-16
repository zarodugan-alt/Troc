#!/usr/bin/env bash
# Push one spike kernel to Kaggle, poll until done, fetch its output.
#
# usage: run_spike.sh <kernel-dir> <metadata-json> <slug> <expected-output>
#   kernel-dir      e.g. kernels/spike
#   metadata-json   source metadata file inside the dir (e.g. kernel-metadata-backend.json)
#   slug            kernel slug (owner part comes from $KAGGLE_USERNAME)
#   expected-output filename the kernel writes (e.g. spike_metrics.json)
#
# Notes on the 2026 kaggle CLI:
#   * `kaggle kernels run` no longer exists — `push` triggers the run.
#   * kernel id must match the authenticated username → rewritten here.
#   * `kaggle kernels status <owner>/<slug>` reports running/complete/error.
set -euo pipefail

DIR="$1"; META_SRC="$2"; SLUG="$3"; EXPECTED="$4"
OWNER="${KAGGLE_USERNAME:?KAGGLE_USERNAME not set}"
FULL="${OWNER}/${SLUG}"
OUTDIR="spike-out/${SLUG}"

# ---- generate kernel-metadata.json with the correct owner ------------------ #
python3 - "$DIR" "$META_SRC" "$FULL" <<'PY'
import json, sys, pathlib
d, src, full = sys.argv[1], sys.argv[2], sys.argv[3]
meta = json.loads(pathlib.Path(d, src).read_text())
meta["id"] = full
pathlib.Path(d, "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"metadata id → {full}")
PY

# ---- push (this also STARTS the run) --------------------------------------- #
echo "Pushing ${FULL} (accelerator: T4 x2)…"
set +e
PUSH_OUT=$(kaggle kernels push -p "$DIR" --accelerator NvidiaTeslaT4 2>&1)
PUSH_CODE=$?
set -e
echo "$PUSH_OUT"
if [ "$PUSH_CODE" -ne 0 ]; then
  {
    echo "### ❌ push failed: ${FULL}"
    echo '```'
    echo "$PUSH_OUT"
    echo '```'
  } >> "$GITHUB_STEP_SUMMARY"
  echo "::error::kaggle kernels push failed for ${FULL} — see job summary"
  exit "$PUSH_CODE"
fi
if echo "$PUSH_OUT" | grep -qi "quota"; then
  echo "::error::Quota exhausted → WAITING_RESET (weekly reset ~Sat 00:00 UTC)"
  exit 3
fi

# ---- poll status ----------------------------------------------------------- #
# `kaggle kernels status` prints a SENTENCE:
#   '<slug> has status "KernelWorkerStatus.COMPLETE"'  (or .ERROR / .QUEUED …)
# so match case-insensitively on substrings, never on the raw whole string.
echo "Polling status of ${FULL}…"
STATUS=""
for i in $(seq 1 60); do            # up to 30 min (spikes are minutes-long)
  sleep 30
  STATUS=$(kaggle kernels status "$FULL" 2>/dev/null || echo unknown)
  LOW=$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')
  echo "  [t+$((i*30))s] ${STATUS}"
  case "$LOW" in
    *complete*|*success*) break ;;
    *error*|*fail*|*cancel*|*dead*)
      LOGS=$(kaggle kernels logs "$FULL" 2>&1 | tail -60 || true)
      {
        echo "### ❌ kernel failed: ${FULL}"
        echo '```'
        echo "$LOGS"
        echo '```'
      } >> "$GITHUB_STEP_SUMMARY"
      echo "::error::kernel ${FULL} failed — log tail:"
      echo "$LOGS" | tail -20 | sed 's/^/::error::kernel-log: /'
      exit 1 ;;
  esac
done
LOW=$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')
case "$LOW" in
  *complete*|*success*) ;;
  *)
    echo "::error::${FULL} still '${STATUS}' after 30 min — check Kaggle session page"
    exit 1 ;;
esac

# ---- fetch outputs --------------------------------------------------------- #
mkdir -p "$OUTDIR"
set +e
FETCH_OUT=$(kaggle kernels output "$FULL" -p "$OUTDIR" --force 2>&1)
FETCH_CODE=$?
set -e
if [ "$FETCH_CODE" -ne 0 ] || [ ! -f "$OUTDIR/$EXPECTED" ]; then
  {
    echo "### ❌ output fetch problem for ${FULL} (expected ${EXPECTED})"
    echo '```'
    echo "$FETCH_OUT"
    echo '```'
    echo "files present:"; ls -la "$OUTDIR" || true
  } >> "$GITHUB_STEP_SUMMARY"
  echo "::error::could not fetch ${EXPECTED} from ${FULL} — see job summary"
  exit 1
fi

{
  echo "### ✅ ${FULL} metrics (${EXPECTED})"
  echo '```json'
  cat "$OUTDIR/$EXPECTED"
  echo ''
  echo '```'
} >> "$GITHUB_STEP_SUMMARY"
# GitHub artifact/log hosts are unreachable from the agent sandbox — surface
# the metrics as an annotation too so they are readable via the API.
echo "::notice::metrics ${FULL} → $(tr -d '\n' < "$OUTDIR/$EXPECTED" | cut -c1-3000)"
echo "Metrics:"
cat "$OUTDIR/$EXPECTED"
