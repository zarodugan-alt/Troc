#!/usr/bin/env bash
# Push the TROC training kernel to Kaggle (push TRIGGERS the run), poll until
# done, surface metrics/failures as GitHub annotations.
#
# usage: run_train.sh <session-seconds>
#
# Session-preserving logic (why this exists):
#   * A push while the kernel is RUNNING would kill the live session and waste
#     GPU quota — so if a session is already alive we WATCH it instead.
# * GitHub jobs cap out long before Kaggle sessions do; when our poll budget
#   ends while training continues, we report progress (last heartbeats) and
#   exit 0 — the NEXT session resumes because train.py pulls this kernel's
#   committed output (checkpoints/) at startup (_restore_prior_output).
# * Annotations are emitted as ONE compact line each: GitHub silently caps
#   per-step annotations and multi-line dumps were getting swallowed.
#
# Cross-session resume (the 2026-12-18 fix): Kaggle gives every session an
# EMPTY /kaggle/working — the old "working persists per-kernel" assumption
# was wrong (v7/v8/v9 all restarted at plan [0,2000]). The bundle now bakes
# in the kernel slug and train.py runs `kaggle kernels output <slug>` before
# recover(). Metrics/logs still come back via kernel logs → annotation.

set -euo pipefail

SCRIPT_T0=$(date +%s)
JOB_CAP_S=$((4 * 60 * 60))     # workflow timeout-minutes: 240

SESSION_S="${1:-43200}"        # Kaggle session cap (-t); GPU max = 12h
POLL_BUDGET_S="${2:-13500}"    # watcher budget; ≤225 min to fit the GH job
DIR="kernels/train"
META_SRC="kernel-metadata.json"
OWNER="${KAGGLE_USERNAME:?KAGGLE_USERNAME not set}"
SLUG="troc-s-001"
FULL="${OWNER}/${SLUG}"
CORPUS_REF="${OWNER}/troc-corpus-v1"

# Heartbeat BEFORE any network call: this repo has a history of silent kaggle
# CLI hangs ("3h of silent unknown"), so the first annotation must land first.
echo "::notice::run_train v2 start — session ${SESSION_S}s, poll budget ${POLL_BUDGET_S}s, kernel ${FULL}"

# Every kaggle call gets a wall-clock timeout: status/list 60s, push 300s,
# logs 180s. `timeout` exits 124 — callers treat that as failure, never hang.
kt() { local t="$1"; shift; timeout "$t" "$@"; }

# ---- auto-continue: keep training without a human ------------------------- #
# One successor push per run, then the caller exits. The successor commit only
# bumps a marker comment inside train.yml (which is in the workflow's own
# paths filter) so the push re-triggers this workflow. Sleeps are bounded so
# the 4h job cap is never exceeded — long waits chain across runs.
push_successor() {              # $1 = workflow file, $2 = reason
  local wf="$1" reason="$2" ts
  # sync to the branch tip FIRST: fixes may have been pushed while this run
  # slept/waited — successors must inherit them, and pushing a commit whose
  # parent is no longer the tip would be rejected (killing the chain).
  # This function is always called from an `if`/`||` context, where bash
  # disables errexit for the WHOLE body — every step must fail loudly itself,
  # otherwise a rejected push falls through to the success echo (observed:
  # "successor run queued" with no run created and the chain dying quietly).
  git fetch -q origin "+refs/heads/$GITHUB_REF_NAME:refs/remotes/origin/$GITHUB_REF_NAME" \
    || { echo "::error::auto-continue: fetch failed — chain broken"; exit 1; }
  git reset --hard -q "origin/$GITHUB_REF_NAME" \
    || { echo "::error::auto-continue: reset-to-tip failed — chain broken"; exit 1; }
  ts=$(date -u +%FT%TZ)
  git config user.name "troc-auto-continue"
  git config user.email "troc-auto-continue@users.noreply.github.com"
  python3 - "$wf" "$ts" <<'PY'
import pathlib, re, sys
p, ts = pathlib.Path(sys.argv[1]), sys.argv[2]
s = p.read_text()
s = re.sub(r"# AUTO-CONTINUE[^\n]*\n?", "", s)
p.write_text(s.rstrip("\n") + f"\n# AUTO-CONTINUE {ts}\n")
PY
  [ $? -eq 0 ] || { echo "::error::auto-continue: marker bump failed — chain broken"; exit 1; }
  git add "$wf" || { echo "::error::auto-continue: git add failed — chain broken"; exit 1; }
  git commit -q -m "auto-continue: ${reason}" \
    || { echo "::error::auto-continue: commit failed — chain broken"; exit 1; }
  git push -q origin "HEAD:refs/heads/${GITHUB_REF_NAME}" \
    || { echo "::error::auto-continue: push rejected — chain broken"; exit 1; }
  echo "::notice::auto-continue → successor run queued (${reason})"
}

quota_continue() {              # $1 = quota row (GPU), $2 = hours a session needs
  # 0 = successor pushed; 1 = no quota signal (caller keeps old behavior)
  local row="$1" need_h="$2"
  local q line remaining reset_t now epoch delay budget sleep_s
  q=$(kt 60 kaggle quota 2>&1 || true)
  line=$(echo "$q" | grep -iE "^[[:space:]]*${row}[[:space:]]" | head -1 || true)
  [ -z "$line" ] && return 1
  remaining=$(echo "$line" | awk '{print $3}' | tr -d 'h')
  reset_t=$(echo "$line" | awk '{print $5}')
  case "$remaining" in *[!0-9.]*|"") return 1 ;; esac
  epoch=$(date -d "$reset_t" +%s 2>/dev/null || true)
  [ -z "${epoch:-}" ] && return 1
  now=$(date +%s)
  delay=$(( epoch + 90 - now )); [ "$delay" -lt 0 ] && delay=0
  budget=$(( SCRIPT_T0 + JOB_CAP_S - now - 300 )); [ "$budget" -lt 60 ] && budget=60
  sleep_s=$delay
  if awk -v r="$remaining" -v n="$need_h" 'BEGIN { exit !(r+0 >= n+0) }'; then
    sleep_s=0                                   # quota fits a session → chain now
  elif [ "$sleep_s" -eq 0 ]; then
    sleep_s=600                                 # reset shown as past, still low → backoff
  fi
  [ "$sleep_s" -gt "$budget" ] && sleep_s=$budget
  if [ "$sleep_s" -gt 0 ]; then
    echo "::notice::quota ${row} ${remaining}h < ${need_h}h needed — auto-continue sleeping ${sleep_s}s (reset ${reset_t}, stage budget ${budget}s)"
    sleep "$sleep_s"
  fi
  push_successor ".github/workflows/train.yml" \
    "quota ${row} ${remaining}h, reset ${reset_t}"
  return 0
}

# ---- free diagnostics (one compact line each) ----------------------------- #
# 1) checkpoint inventory: proves whether /kaggle/working persisted across
#    sessions (run 49904345982 restarted at step 0 despite run
#    49854655313 completing 2000/2000 — resume state must be visible).
# 2) TPU slot + quota: the troc1-tpu-001 request queued 2026-12-16; one
#    line tells us whether it ever started and how much quota it burned.
FILES_OUT=$(kt 60 kaggle kernels files "$FULL" 2>&1 | head -40 || true)
echo "::notice::kernel files → $(echo "$FILES_OUT" | tr '\n' '|' | cut -c1-700)"
TPU_STATUS=$(kt 60 kaggle kernels status "${KAGGLE_USERNAME}/troc1-tpu-001" 2>&1 || true)
QUOTA_LINE=$(kt 60 kaggle quota 2>&1 | grep -iE "GPU|TPU" | head -4 | tr '\n' '|' || true)
echo "::notice::tpu-slot → $(echo "$TPU_STATUS" | tr '\n' '|' | cut -c1-250) · quota → $(echo "$QUOTA_LINE" | cut -c1-350)"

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

# ---- stamp the kernel slug into the bundle --------------------------------- #
# In-session restore: Kaggle sessions start with an EMPTY /kaggle/working, so
# train.py pulls the previous session's committed output (checkpoints/) before
# recover(). The slug can't be an env var inside the kernel — bake it in.
python3 - "$DIR/train_full.py" "$FULL" <<'PY'
import pathlib, sys
p, full = pathlib.Path(sys.argv[1]), sys.argv[2]
s = p.read_text()
marker = 'TROC_KERNEL_SLUG = ""'
if marker not in s:
    raise SystemExit(f"slug marker {marker!r} missing from {p} — bundle changed?")
p.write_text(s.replace(marker, f'TROC_KERNEL_SLUG = "{full}"', 1))
print(f"stamped {p.name} → {full}")
PY

# ---- fetch logs (retry: stream lags right at session end) ----------------- #
fetch_logs() {
  local out=""
  for attempt in 1 2 3 4 5; do
    out=$(kt 180 kaggle kernels logs "$FULL" 2>&1 | tail -400 || true)
    [ -n "$out" ] && { echo "$out"; return 0; }
    echo "  logs empty (attempt ${attempt}) — retrying in 12s…" >&2
    sleep 12
  done
  echo "$out"
}

# ---- compact single-line annotation from log text ------------------------- #
emit_progress() {  # $1 = log text, $2 = notice|error, $3 = prefix
  local lines eval_line
  eval_line=$(echo "$1" | grep "EVAL_PPL_JSON:" | tail -1 || true)
  lines=$( { echo "$1" | grep -E "step=[0-9]+ loss=" | tail -6 || true
             [ -n "$eval_line" ] && { echo "--- held-out ppl ---"; echo "$eval_line"; }
             echo "--- errors ---"
             echo "$1" | grep -iE "error|exception|out of memory|killed|assert|refus" | tail -6 || true
           } | tr '\n' '|' )
  echo "::$2::$3 $(echo "$lines" | cut -c1-3500)"
}

# ---- decide: push a new session, or watch the live one -------------------- #
set +e
PRE_STATUS=$(kt 60 kaggle kernels status "$FULL" 2>&1)
PRE_CODE=$?
if [ "$PRE_CODE" -eq 124 ]; then            # timed out → one retry, never hang
  echo "  pre-push status timed out — retrying once"
  PRE_STATUS=$(kt 60 kaggle kernels status "$FULL" 2>&1)
  PRE_CODE=$?
fi
set -e
PRE_LOW=$(echo "$PRE_STATUS" | tr '[:upper:]' '[:lower:]')
echo "pre-push status (exit ${PRE_CODE}): ${PRE_STATUS}"
echo "::notice::pre-push status exit=${PRE_CODE} → $(echo "$PRE_STATUS" | tr '\n' '|' | cut -c1-300)"
if [ "$PRE_CODE" -eq 124 ]; then
  echo "::error::kaggle kernels status hung twice (60s timeouts) — refusing to push blind (could kill a live training session). Re-run this workflow."
  exit 1
fi

if [ "$PRE_CODE" -eq 0 ] && echo "$PRE_LOW" | grep -qE "running|queued"; then
  echo "::notice::kernel already alive (${PRE_STATUS}) — watching WITHOUT push so the live session isn't killed"
else
  # never start a session we can't finish: low remaining quota → bridge to
  # the reset instead (Kaggle would accept the push and kill it mid-session).
  PREQ=$(kt 60 kaggle quota 2>&1 || true)
  PREH=$(echo "$PREQ" | grep -iE "^[[:space:]]*GPU[[:space:]]" | head -1 \
    | awk '{print $3}' | tr -d 'h' || true)
  if [ -n "$PREH" ] && awk -v r="$PREH" -v n=3.6 'BEGIN { exit !(r+0 < n+0) }'; then
    echo "::notice::pre-push quota ${PREH}h < 3.6h needed — bridging instead of pushing"
    if quota_continue GPU 3.6; then
      exit 0
    fi
  fi
  echo "Pushing ${FULL} (T4, session ${SESSION_S}s)…"
  set +e
  PUSH_OUT=$(kt 300 kaggle kernels push -p "$DIR" --accelerator NvidiaTeslaT4 -t "$SESSION_S" 2>&1)
  PUSH_CODE=$?
  set -e
  echo "$PUSH_OUT"
  echo "::notice::push exit=${PUSH_CODE} → $(echo "$PUSH_OUT" | tr '\n' '|' | cut -c1-500)"
  # quota refusal is checked BEFORE the exit-code bail-out: Kaggle may print
  # the quota message with either exit code, and the auto-continue chain must
  # own that case (bridge to the reset) instead of dying here.
  if echo "$PUSH_OUT" | grep -qi "quota"; then
    if quota_continue GPU 3.6; then
      exit 0
    fi
    echo "::error::Quota exhausted → WAITING_RESET (weekly reset ~Sat 00:00 UTC)"
    exit 3
  fi
  if [ "$PUSH_CODE" -ne 0 ]; then
    echo "::error::kaggle kernels push failed for ${FULL} (exit ${PUSH_CODE}): $(echo "$PUSH_OUT" | head -5 | tr '\n' '|' | cut -c1-1500)"
    exit "$PUSH_CODE"
  fi
fi

# ---- poll status ---------------------------------------------------------- #
# `kaggle kernels status` prints '<slug> has status "KernelWorkerStatus.X"'
echo "Polling ${FULL}…"
POLL_MAX=$(( (POLL_BUDGET_S + 59) / 60 ))
[ "$POLL_MAX" -gt 225 ] && POLL_MAX=225   # GitHub job budget (240 min) headroom
STATUS=""
for i in $(seq 1 "$POLL_MAX"); do
  sleep 60
  STATUS=$(kt 60 kaggle kernels status "$FULL" 2>&1 || echo "STATUS_CMD_FAILED")
  LOW=$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')
  echo "  [t+${i}min] ${STATUS}"
  case "$LOW" in
    *complete*|*success*) break ;;
    *status_cmd_failed*|*not*found*)
      sleep 8
      LOGS=$(fetch_logs)
      if [ -z "$LOGS" ]; then
        echo "::error::status command failed AND logs unavailable → ${STATUS}"
        exit 1
      fi
      emit_progress "$LOGS" error "status lost (${STATUS}) →"
      { echo "### ❌ status lost"; echo '```'; echo "$LOGS"; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
      exit 1 ;;
    *error*|*fail*|*cancel*|*dead*)
      sleep 10   # let the final traceback flush into the log stream
      LOGS=$(fetch_logs)
      {
        echo "### ❌ training kernel failed: ${FULL}"
        echo '```'; echo "$LOGS"; echo '```'
      } >> "$GITHUB_STEP_SUMMARY"
      if [ -z "$LOGS" ]; then
        echo "::error::train kernel ${FULL} failed — logs unavailable (likely session-limit kill). Checkpoints persist in /kaggle/working — rerun to RESUME."
        exit 1
      fi
      emit_progress "$LOGS" error "train kernel ${FULL} failed →"
      exit 1 ;;
  esac
done

LOW=$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')
case "$LOW" in
  *complete*|*success*) ;;
  *)
    # poll budget exhausted while the kernel is still training — report
    # progress and bow out politely (resume is automatic on the next run).
    LOGS=$(fetch_logs)
    {
      echo "### ⏳ still training: ${FULL}"
      echo '```'; echo "$LOGS" | tail -80; echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
    emit_progress "$LOGS" notice "still training after ${POLL_MAX}min (${STATUS}) →"
    echo "::notice::re-run 'Train TROC-S' to continue monitoring — checkpoints persist in /kaggle/working and the next push resumes automatically."
    push_successor ".github/workflows/train.yml" \
      "watch continuation — session still training" \
      || echo "::error::successor push failed — re-run Train TROC-S manually"
    exit 0 ;;
esac

# ---- success: pull metrics line out of the kernel logs -------------------- #
# give the in-kernel tail (EDGE export ≈30s + log stream flush) time to land
# before the final fetch — otherwise EDGE_JSON is missing from annotations.
sleep 45
LOGS=$(fetch_logs)
METRIC_LINE=$(echo "$LOGS" | grep "TRAIN_METRICS_JSON:" | tail -1 | cut -d: -f2- || true)
if [ -n "$METRIC_LINE" ]; then
  echo "::notice::train metrics → ${METRIC_LINE}"
else
  echo "::warning::kernel succeeded but produced no TRAIN_METRICS_JSON line"
fi
EVAL_LINE=$(echo "$LOGS" | grep "EVAL_PPL_JSON:" | tail -1 | cut -d: -f2- || true)
if [ -n "$EVAL_LINE" ]; then
  echo "::notice::held-out ppl → ${EVAL_LINE}"
fi
EVAL_SKIP=$(echo "$LOGS" | grep "EVAL_SKIP:" | tail -1 | cut -d: -f2- || true)
if [ -n "$EVAL_SKIP" ]; then
  echo "::notice::held-out eval skipped → ${EVAL_SKIP}"
fi
GEN_LINE=$(echo "$LOGS" | grep "GEN_JSON:" | tail -1 | cut -d: -f2- || true)
GEN_STATUS=$(echo "$LOGS" | grep -E "GEN_SKIP:|GEN_FAILED:" | tail -1 | cut -d: -f2- || true)
RESUME_LINE=$(echo "$LOGS" | grep -E "\[restore\]|\[resume\]|\[plan\]" | tail -3 | tr '\n' '|' || true)
if [ -n "$GEN_LINE" ]; then
  echo "::notice::generated text → ${GEN_LINE}"
elif [ -n "$GEN_STATUS" ]; then
  echo "::notice::generation did not run → ${GEN_STATUS}"
fi
if [ -n "$RESUME_LINE" ]; then
  echo "::notice::resume/restore → ${RESUME_LINE}"
fi
EDGE_LINE=$(echo "$LOGS" | grep "EDGE_JSON:" | tail -1 | cut -d: -f2- || true)
EDGE_STATUS=$(echo "$LOGS" | grep "EDGE_FAILED:" | tail -1 | cut -d: -f2- || true)
if [ -n "$EDGE_LINE" ]; then
  echo "::notice::edge export → ${EDGE_LINE}"
elif [ -n "$EDGE_STATUS" ]; then
  echo "::notice::edge export failed → ${EDGE_STATUS}"
fi
HB=$(echo "$LOGS" | grep -E "step=[0-9]+ loss=" | tail -3 || true)
{ echo "### ✅ ${FULL}"; echo '```'; echo "$HB"
  [ -n "$GEN_LINE" ] && { echo; echo "generated:"; echo "$GEN_LINE"; }
  [ -n "$GEN_STATUS" ] && { echo; echo "generation status: $GEN_STATUS"; }
  [ -n "$RESUME_LINE" ] && { echo; echo "resume: $RESUME_LINE"; }
  [ -n "$EDGE_LINE" ] && { echo; echo "edge: $EDGE_LINE"; }
  echo '```'; } >> "$GITHUB_STEP_SUMMARY"
# session complete → chain the next one autonomously (quota-aware; no-op
# when the quota signal is unavailable, preserving the manual cadence)
quota_continue GPU 3.6 || true
echo "Training run complete."
