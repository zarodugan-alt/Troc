#!/usr/bin/env bash
# Push the TROC training kernel to Kaggle (push TRIGGERS the run), poll until
# done, surface metrics/failures as GitHub annotations.
#
# usage: run_train_tpu.sh <session-seconds> [pool]
#   pool: tpu (default; slug troc1-tpu-001, TpuV5E8 — Kaggle's 2026 TPU
#         shape; the retired TPUv3-8 is silently substituted server-side,
#         so we request the current name directly) | gpu (troc-s-001, T4).
#
# Quota preflight: `kaggle quota` reports exact remaining GPU/TPU hours.
# If the pool's remaining hours < session hours → exit 3 WAITING_RESET
# (the workflow stops instead of burning a refused push). Refusal parsing
# after push stays as a fallback for older CLIs.
#
# Why no output fetch: checkpoints (GBs) stay in /kaggle/working — Kaggle
# persists that per-kernel, so a re-run RESUMES from the newest checkpoint
# (that is the kill-test story). Small metrics come back via kernel logs →
# annotation; GitHub artifact hosts are unreachable from the agent sandbox.

set -euo pipefail

# Every kaggle call gets a wall-clock timeout (their v2 lesson: the CLI has
# a history of multi-hour silent hangs). `timeout` exits 124 — callers treat
# that as failure, never hang.
kt() { local t="$1"; shift; timeout "$t" "$@"; }

# ---- auto-continue (same design as run_train.sh) -------------------------- #
SCRIPT_T0=$(date +%s)
JOB_CAP_S=$((330 * 60))        # workflow timeout-minutes: 330
push_successor() {              # $1 = workflow file, $2 = reason
  local wf="$1" reason="$2" ts
  # sync to the branch tip FIRST (inherit fixes pushed while waiting; a
  # non-fast-forward successor push would otherwise kill the chain)
  # Called from `if`/`||` contexts → errexit disabled in the whole body;
  # every step must fail loudly or a rejected push masquerades as success.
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
    || { echo "::error::auto-commit failed — chain broken"; exit 1; }
  git push -q origin "HEAD:refs/heads/${GITHUB_REF_NAME}" \
    || { echo "::error::auto-continue: push rejected — chain broken"; exit 1; }
  echo "::notice::auto-continue → successor run queued (${reason})"
}
quota_continue() {              # $1 = quota row, $2 = hours a session needs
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
    sleep_s=0
  elif [ "$sleep_s" -eq 0 ]; then
    sleep_s=600
  fi
  [ "$sleep_s" -gt "$budget" ] && sleep_s=$budget
  if [ "$sleep_s" -gt 0 ]; then
    echo "::notice::quota ${row} ${remaining}h < ${need_h}h needed — auto-continue sleeping ${sleep_s}s (reset ${reset_t}, stage budget ${budget}s)"
    sleep "$sleep_s"
  fi
  push_successor ".github/workflows/train-tpu.yml" \
    "quota ${row} ${remaining}h, reset ${reset_t}"
  return 0
}

SESSION_S="${1:-10800}"
POOL="${2:-tpu}"
DIR="kernels/train"
META_SRC="kernel-metadata.json"
OWNER="${KAGGLE_USERNAME:?KAGGLE_USERNAME not set}"
case "$POOL" in
  tpu) SLUG="troc1-tpu-001"; ACCEL="TpuV5E8"; QUOTA_KEY="TPU" ;;
  gpu) SLUG="troc-s-001";    ACCEL="NvidiaTeslaT4"; QUOTA_KEY="GPU" ;;
  *) echo "::error::unknown pool '${POOL}' (use gpu|tpu)"; exit 2 ;;
esac
FULL="${OWNER}/${SLUG}"
CORPUS_REF="${OWNER}/troc-corpus-v1"
# hours a session needs before we're willing to start one (T4 fresh session
# ≈3.4h; TPU speed unmeasured → conservative 2.0h)
NEED_H=2.0
if [ "$POOL" = "gpu" ]; then NEED_H=3.6; fi

# ---- quota preflight: exact remaining hours, no guessing ------------------ #
QUOTA_OUT=$(kt 60 kaggle quota 2>&1 || true)
echo "$QUOTA_OUT" | sed 's/^/[quota] /'
echo "$QUOTA_OUT" | grep -iE "$QUOTA_KEY" | head -3 \
  | sed 's/^/::notice::quota /' || true
REMAIN_H=$(printf '%s' "$QUOTA_OUT" | python3 -c '
import re, sys
pool = sys.argv[1]
t = sys.stdin.read()
# table row: <POOL> [used]h [remaining]h [total]h  (borders tolerated)
m = re.search(rf"{pool}[^0-9]*([\d.]+)h[^0-9]*([\d.]+)h[^0-9]*([\d.]+)h", t, re.I)
print(m.group(2) if m else "")
' "$QUOTA_KEY" || echo "")
SESSION_H=$(python3 -c "import sys; print(f'{int(sys.argv[1])/3600:.2f}')" "$SESSION_S")
if [ -n "$REMAIN_H" ]; then
  NEED=$(python3 -c "print(float('$SESSION_H') + 0.25)")
  if python3 -c "import sys; sys.exit(0 if float('$REMAIN_H') >= float('$NEED') else 1)"; then
    echo "[quota] $QUOTA_KEY remaining=${REMAIN_H}h ≥ session ${SESSION_H}h + 0.25h ✓"
  else
    echo "::error::WAITING_RESET — $QUOTA_KEY remaining ${REMAIN_H}h < session ${SESSION_H}h. Weekly reset ~Sat 00:00 UTC."
    exit 3
  fi
else
  echo "::warning::could not parse '$QUOTA_KEY' remaining from kaggle quota — proceeding (push refusal is the fallback detector)"
fi

echo "::notice::run_train-tpu start — session ${SESSION_S}s, pool ${POOL}, slug ${SLUG}"

# ---- generate kernel-metadata.json: correct owner + attached corpus ------- #
python3 - "$DIR" "$META_SRC" "$FULL" "$CORPUS_REF" "$POOL" <<'PY'
import json, sys, pathlib
d, src, full, corpus, pool = sys.argv[1:6]
meta = json.loads(pathlib.Path(d, src).read_text())
meta["id"] = full
# Kaggle 409s SaveKernel when the title doesn't slugify to the id slug
# ("title does not resolve to the specified id") — force slug-exact title.
meta["title"] = full.split("/", 1)[1]
meta["dataset_sources"] = [corpus]
if pool == "tpu":
    # --accelerator sets machine_shape (authoritative); clear the GPU flag
    # so the request cannot be read as a conflicting dual-accelerator job.
    meta["enable_gpu"] = False
    meta["enable_tpu"] = True
pathlib.Path(d, "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"metadata id → {full}; title → {meta['title']}; dataset → {corpus}; "
      f"pool → {pool}")
PY

# ---- stamp the kernel slug into the bundle --------------------------------- #
# In-session restore (same as run_train.sh): the kernel pulls its previous
# committed output at startup so checkpoints resume instead of restarting.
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

# Kaggle script kernels do not inherit GitHub Actions job env. Inject the
# requested trainer settings into the single-file artifact before pushing.
python3 - "$DIR/train_full.py" <<'PY'
import os, pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()
marker = '_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")'
if marker not in s:
    raise SystemExit("trainer config injection marker missing from bundle")
keys = ("TROC_CONFIG", "TROC_SEQ", "TROC_BATCH", "TROC_MAX_STEPS",
        "TROC_STEPS_PER_SESSION", "TROC_WARMUP", "TROC_CKPT",
        "TROC_CKPT_EVERY", "TROC_AMP")
settings = {k: os.environ[k] for k in keys if os.environ.get(k) is not None}
s = s.replace(marker, marker + f"\n_os.environ.update({settings!r})", 1)
p.write_text(s)
print("injected Kaggle trainer settings: " + ", ".join(sorted(settings)))
PY

# ---- pre-push: never stomp an in-flight QUEUED request ------------------- #
# Kaggle allows ONE batch TPU session per account ("Maximum batch TPU
# session count of 1 reached"). If OUR slug is already QUEUED, that request
# IS the training job: pushing again is rejected anyway, and deleting it
# resets the queue we are waiting on (self-sabotage). Wait instead — the
# poll below owns the queue clock. TROC_SLOT_RESET=1 = last-resort delete
# of a never-run kernel (checkpoint-guarded) when a queue looks abandoned.
PRE=$(kt 60 kaggle kernels status "$FULL" 2>&1 || true)
echo "[pre-push] ${FULL}: ${PRE}"
SKIP_PUSH=0
if echo "$PRE" | grep -qi "queued"; then
  if [ "${TROC_SLOT_RESET:-0}" = "1" ]; then
    FILES=$(kt 60 kaggle kernels files "$FULL" 2>&1 || true)
    echo "[slot-reset] files: $(echo "$FILES" | tr '\n' '|' | cut -c1-300)"
    if echo "$FILES" | grep -qE "state\.pt|meta\.json|ckpt-"; then
      # resume state exists → NEVER delete; waiting is always safe
      SKIP_PUSH=1
      echo "::notice::${FULL} queued WITH checkpoints — waiting WITHOUT push (delete would destroy resume state)"
    else
      echo "::notice::TROC_SLOT_RESET=1 — deleting never-run ${FULL} to release the stale queue"
      kt 60 kaggle kernels delete "$FULL" -y \
        || { echo "::error::kernels delete failed"; exit 1; }
      sleep 15
    fi
  else
    SKIP_PUSH=1
    echo "::notice::${FULL} already QUEUED (in-flight request) — waiting WITHOUT push; queue clock runs in the poll below"
  fi
fi

# ---- push (this also STARTS the run) ------------------------------------- #
if [ "$SKIP_PUSH" -eq 0 ]; then
  # never start a session we can't finish: low remaining quota → bridge
  PREQ=$(kt 60 kaggle quota 2>&1 || true)
  PREH=$(echo "$PREQ" | grep -iE "^[[:space:]]*${QUOTA_KEY}[[:space:]]" | head -1 \
    | awk '{print $3}' | tr -d 'h' || true)
  if [ -n "$PREH" ] && awk -v r="$PREH" -v n="$NEED_H" 'BEGIN { exit !(r+0 < n+0) }'; then
    echo "::notice::pre-push quota ${PREH}h < ${NEED_H}h needed — exiting clean; the hourly cron retries (reset 2026-12-19T00:00Z)"
    exit 0
  fi
  echo "Pushing ${FULL} (${ACCEL}, session ${SESSION_S}s)…"
  set +e
  PUSH_OUT=""
  PUSH_CODE=1
  for attempt in $(seq 1 31); do
    PUSH_OUT=$(kt 300 kaggle kernels push -p "$DIR" --accelerator "$ACCEL" -t "$SESSION_S" 2>&1)
    PUSH_CODE=$?
    if echo "$PUSH_OUT" | grep -q "Maximum batch TPU session count"; then
      echo "::notice::TPU slot busy at push (attempt ${attempt}/31) — waiting 60s"
      sleep 60
      continue
    fi
    break
  done
  set -e
  echo "$PUSH_OUT"
  echo "::notice::push exit=${PUSH_CODE} → $(echo "$PUSH_OUT" | tr '\n' '|' | cut -c1-500)"
  # quota refusal before the exit-code bail-out (either exit code carries the
  # message). Exit clean — the hourly cron retries after the weekly reset
  # (self-push abandoned: GITHUB_TOKEN cannot push, see HANDOFF.md).
  if echo "$PUSH_OUT" | grep -qi "quota"; then
    echo "::notice::push refused on quota — hourly cron retries after the weekly reset (Sat 00:00 UTC)"
    exit 0
  fi
  if [ "$PUSH_CODE" -ne 0 ]; then
    echo "::error::kaggle kernels push failed for ${FULL}: $(echo "$PUSH_OUT" | head -5 | tr '\n' '|')"
    exit "$PUSH_CODE"
  fi
  LIST_OUT=$(kt 60 kaggle kernels list --mine --page-size 5 2>&1 || true)
  echo "::notice::my kernels after push → $(echo "$LIST_OUT" | tr '\n' '|' | cut -c1-400)"
fi

# ---- poll status ---------------------------------------------------------- #
# `kaggle kernels status` prints '<slug> has status "KernelWorkerStatus.X"'
# QUEUED ≠ failure: TPU capacity queues can outlast the session window
# (observed: 3h stuck QUEUED, quota untouched) — the queue gets its own
# grace clock and the session budget starts only once RUNNING.
echo "Polling ${FULL}…"
QUEUE_GRACE_MIN=$(( (${QUEUE_GRACE_S:-7200} + 59) / 60 ))   # default 120 min
SESSION_MIN=$(( (SESSION_S + 59) / 60 ))
POLL_MAX=$(( QUEUE_GRACE_MIN + SESSION_MIN + 5 ))
# never outlive the GitHub job (timeout-minutes: 330) — stop polling early
# with the session still alive and let a successor run take over, so a long
# session can't kill the wait/train chain via a hard job kill.
AVAIL_MIN=$(( (JOB_CAP_S - ( $(date +%s) - SCRIPT_T0 ) - 600) / 60 ))
if [ "$AVAIL_MIN" -lt 1 ]; then AVAIL_MIN=1; fi
if [ "$POLL_MAX" -gt "$AVAIL_MIN" ]; then POLL_MAX=$AVAIL_MIN; fi
STATUS=""
QMIN=0
RMIN=0
SEEN_RUNNING=0
for i in $(seq 1 "$POLL_MAX"); do
  sleep 60
  # keep stderr: a 404/not-found must be visible, not silently "unknown"
  STATUS=$(kt 60 kaggle kernels status "$FULL" 2>&1 || echo "STATUS_CMD_FAILED")
  LOW=$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')
  echo "  [t+${i}min q=${QMIN} r=${RMIN}] ${STATUS}"
  case "$LOW" in
    *complete*|*success*) break ;;
    *queued*|*starting*|*pending*)
      QMIN=$((QMIN + 1))
      case "$QMIN" in 10|30|60)
        echo "::notice::still QUEUED after ${QMIN}min (TPU capacity queue?) — grace ${QUEUE_GRACE_MIN}min, quota untouched"
        ;; esac
      if [ "$QMIN" -gt "$QUEUE_GRACE_MIN" ]; then
        echo "::notice::${FULL} never left QUEUE after ${QUEUE_GRACE_MIN}min — exiting clean; the hourly cron keeps waiting (NO quota consumed, request stays queued)"
        exit 0
      fi
      continue ;;
    *running*|*processing*)
      if [ "$SEEN_RUNNING" -eq 0 ]; then
        SEEN_RUNNING=1
        echo "::notice::session RUNNING after ${QMIN}min queued — session budget ${SESSION_MIN}min starts now"
      fi
      RMIN=$((RMIN + 1))
      if [ "$RMIN" -gt "$SESSION_MIN" ]; then
        echo "::error::${FULL} still RUNNING past the ${SESSION_MIN}min session cap (kill lag) — check the kernel page"
        exit 1
      fi
      continue ;;
    *status_cmd_failed*|*not*found*|*error*|*fail*|*cancel*|*dead*)
      sleep 8   # let the final traceback flush into the log stream
      LOGS=""
      for attempt in 1 2 3 4; do
        LOGS=$(kt 180 kaggle kernels logs "$FULL" 2>&1 | tail -300 || true)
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
  *running*|*queued*|*starting*|*processing*|*pending*)
    # poll window over but the session/queue is alive → hourly cron re-attaches
    echo "::notice::${FULL} still '${STATUS}' at poll end — hourly cron run re-attaches"
    exit 0 ;;
  *) echo "::error::${FULL} unexpected '${STATUS}' after queue-grace + session window"; exit 1 ;;
esac

# ---- success: pull metrics line out of the kernel logs -------------------- #
# let the in-kernel tail (EDGE export ≈30s + stream flush) land first
sleep 45
LOGS=$(kt 180 kaggle kernels logs "$FULL" 2>&1 || true)
METRIC_LINE=$(echo "$LOGS" | grep "TRAIN_METRICS_JSON:" | tail -1 | cut -d: -f2-)
if [ -n "$METRIC_LINE" ]; then
  echo "::notice::train metrics → ${METRIC_LINE}"
else
  echo "::warning::kernel succeeded but produced no TRAIN_METRICS_JSON line"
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
# session complete → report quota; the next session starts on the next
# hourly cron run (no self-push: GITHUB_TOKEN cannot push to this repo)
QUOTA_TAIL=$(kt 60 kaggle quota 2>&1 | grep -iE "^[[:space:]]*${QUOTA_KEY}[[:space:]]" | head -1 || true)
echo "::notice::post-session quota → ${QUOTA_TAIL:-unknown} — next session starts on the next hourly cron"
echo "Training run complete."
