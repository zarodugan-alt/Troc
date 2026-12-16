#!/usr/bin/env bash
# Push the TROC training kernel to Kaggle (push TRIGGERS the run), poll until
# done, surface metrics/failures as GitHub annotations.
#
# usage: run_train.sh <session-seconds>
#
# Why no output fetch: checkpoints (GBs) stay in /kaggle/working — Kaggle
# persists that per-kernel, so a re-run RESUMES from the newest checkpoint
# (that is the kill-test story). Small metrics come back via kernel logs →
# annotation; GitHub artifact hosts are unreachable from the agent sandbox.

set -euo pipefail

SESSION_S="${1:-10800}"
DIR="kernels/train"
META_SRC="kernel-metadata.json"
OWNER="${KAGGLE_USERNAME:?KAGGLE_USERNAME not set}"
SLUG="troc-s-001"
FULL="${OWNER}/${SLUG}"
CORPUS_REF="${OWNER}/troc-corpus-v1"

# ---- generate kernel-metadata.json: correct owner + attached corpus ------- #
python3 - "$DIR" "$META_SRC" "$FULL" "$CORPUS_REF" <<'PY'
import json, sys, pathlib
d, src, full, corpus = sys.argv[1:5]
meta = json.loads(pathlib.Path(d, src).read_text())
meta["id"] = full
meta["dataset_sources"] = [corpus]
pathlib.Path(d, "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"metadata id → {full}; dataset → {corpus}")
PY

# ---- push (this also STARTS the run) ------------------------------------- #
echo "Pushing ${FULL} (T4, session ${SESSION_S}s)…"
set +e
PUSH_OUT=$(kaggle kernels push -p "$DIR" --accelerator NvidiaTeslaT4 -t "$SESSION_S" 2>&1)
PUSH_CODE=$?
set -e
echo "$PUSH_OUT"
echo "::notice::push exit=${PUSH_CODE} → $(echo "$PUSH_OUT" | tr '\n' '|' | cut -c1-500)"
if [ "$PUSH_CODE" -ne 0 ]; then
  echo "::error::kaggle kernels push failed for ${FULL}: $(echo "$PUSH_OUT" | head -5 | tr '\n' '|')"
  exit "$PUSH_CODE"
fi
LIST_OUT=$(kaggle kernels list --mine --page-size 5 2>&1 || true)
echo "::notice::my kernels after push → $(echo "$LIST_OUT" | tr '\n' '|' | cut -c1-400)"
if echo "$PUSH_OUT" | grep -qi "quota"; then
  echo "::error::Quota exhausted → WAITING_RESET (weekly reset ~Sat 00:00 UTC)"
  exit 3
fi

# ---- poll status ---------------------------------------------------------- #
# `kaggle kernels status` prints '<slug> has status "KernelWorkerStatus.X"'
echo "Polling ${FULL}…"
POLL_MAX=$(( (SESSION_S + 59) / 60 ))   # one poll per minute
STATUS=""
for i in $(seq 1 "$POLL_MAX"); do
  sleep 60
  # keep stderr: a 404/not-found must be visible, not silently "unknown"
  STATUS=$(kaggle kernels status "$FULL" 2>&1 || echo "STATUS_CMD_FAILED")
  LOW=$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')
  echo "  [t+${i}min] ${STATUS}"
  case "$LOW" in
    *complete*|*success*) break ;;
    *status_cmd_failed*|*not*found*|*error*|*fail*|*cancel*|*dead*)
      sleep 8   # let the final traceback flush into the log stream
      LOGS=""
      for attempt in 1 2 3 4; do
        LOGS=$(kaggle kernels logs "$FULL" 2>&1 | tail -300 || true)
        [ -n "$LOGS" ] && break
        echo "  logs empty (attempt ${attempt}) — retrying in 10s…"
        sleep 10
      done
      if [ -z "$LOGS" ]; then
        echo "::warning::logs unavailable (likely a session-limit kill). Checkpoints persist in /kaggle/working — rerun this workflow to RESUME training."
        exit 1
      fi
      {
        echo "### ❌ training kernel failed: ${FULL}"
        echo '```'
        echo "$LOGS"
        echo '```'
      } >> "$GITHUB_STEP_SUMMARY"
      echo "::error::train kernel ${FULL} failed — exception lines:"
      echo "$LOGS" | grep -iE 'error|exception|memory|killed|assert' \
        | grep -v 'train-log' | tail -8 | sed 's/^/::error::kernel-err: /'
      echo "$LOGS" | tail -12 | sed 's/^/::error::train-log: /'
      exit 1 ;;
  esac
done
LOW=$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')
case "$LOW" in
  *complete*|*success*) ;;
  *) echo "::error::${FULL} still '${STATUS}' after session timeout"; exit 1 ;;
esac

# ---- success: pull metrics line out of the kernel logs -------------------- #
LOGS=$(kaggle kernels logs "$FULL" 2>&1 || true)
METRIC_LINE=$(echo "$LOGS" | grep "TRAIN_METRICS_JSON:" | tail -1 | cut -d: -f2-)
if [ -n "$METRIC_LINE" ]; then
  echo "::notice::train metrics → ${METRIC_LINE}"
else
  echo "::warning::kernel succeeded but produced no TRAIN_METRICS_JSON line"
fi
HB=$(echo "$LOGS" | grep -E "step=[0-9]+ loss=" | tail -3)
{ echo "### ✅ ${FULL}"; echo '```'; echo "$HB"; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
echo "Training run complete."
