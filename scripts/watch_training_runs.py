#!/usr/bin/env python3
"""Low-rate watcher for the latest TROC training Actions runs (requires gh auth)."""
import json
import subprocess
import time
from datetime import datetime, timezone

REPO = "zarodugan-alt/Troc"
WORKFLOWS = {"Train TROC-S", "Train TROC1 (TPU)"}
POLL_SECONDS = 300
SEEN = {}


def gh(*args):
    p = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=60)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout).strip())
    return p.stdout


def say(msg):
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}", flush=True)


def annotations(run_id):
    jobs = json.loads(gh("api", f"repos/{REPO}/actions/runs/{run_id}/jobs"))
    for job in jobs.get("jobs", []):
        jid = str(job["id"])
        say(f"  job {jid} {job.get('name')}: {job.get('conclusion')}")
        anns = json.loads(gh("api", f"repos/{REPO}/check-runs/{jid}/annotations", "--paginate"))
        for a in anns:
            msg = a.get("message", "").replace("\n", " ")
            if any(k in msg for k in ("TRAIN_METRICS_JSON", "GEN_JSON", "GEN_FAILED", "GEN_SKIP", "EDGE_JSON", "EDGE_FAILED", "[restore]", "[resume]", "[plan]", "::error::", "quota")) or a.get("annotation_level") == "failure":
                say("  RESULT " + msg[:2500])


say("TROC watcher active; 5-minute cadence; existing historical completions are skipped")
while True:
    try:
        runs = json.loads(gh("run", "list", "--repo", REPO, "--limit", "10", "--json", "databaseId,workflowName,status,conclusion,headBranch"))
        for run in runs:
            if run.get("workflowName") not in WORKFLOWS:
                continue
            rid = str(run["databaseId"])
            status = run.get("status", "unknown")
            state = status + "/" + (run.get("conclusion") or "-")
            label = f"{run.get('workflowName')} {rid} [{run.get('headBranch')}]"
            previous = SEEN.get(rid)
            if previous != state:
                say(f"{label}: {state}")
                SEEN[rid] = state
                # Only retrieve annotations on a transition observed live, not
                # for old completed runs returned in the initial inventory.
                if status == "completed" and previous is not None:
                    try:
                        annotations(rid)
                    except Exception as exc:
                        say(f"  annotation retrieval failed: {exc}")
    except Exception as exc:
        say(f"watch error: {exc}")
    time.sleep(POLL_SECONDS)
