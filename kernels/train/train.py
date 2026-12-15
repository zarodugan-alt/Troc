#!/usr/bin/env python3
"""TROC training kernel — Kaggle script kernel (Phase 0 skeleton).

Implements the *safety machinery* that everything else depends on (ARCH §8, §13):
  * backend detection (cuda x2 / tpu / cpu)
  * quota-refusal parsing  (Kaggle API does not report remaining quota)
  * atomic checkpoints + resume-with-offset
  * metric heartbeat every N minutes (teacher reads partial runs)
  * WSD-friendly step bookkeeping

The actual model/data loop is Phase 1/2 (TODO markers below); this file is
designed to be *executed as-is* on Kaggle so the plumbing is proven before
any GPU-hour is spent on training.

Kernel is internet-OFF during training: data comes from attached Kaggle
Datasets (state lives there too — 20GB /kaggle/working is NOT the store).
"""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

# --------------------------------------------------------------------------- #
# env / paths
# --------------------------------------------------------------------------- #
WORK = Path("/kaggle/working") if Path("/kaggle").exists() else Path("./artifacts")
CKPT_ROOT = WORK / "checkpoints"
HEARTBEAT = WORK / "heartbeat.json"
STATE_FILE = WORK / "run_state.json"          # pool/state-machine bookkeeping

HEARTBEAT_INTERVAL_S = 600                    # 10 minutes (ARCH §8)
REFUSAL_PATTERNS = [
    "maximum weekly gpu quota",
    "maximum weekly tpu quota",
    "quota.*reached",
    "exceeded your current quota",
]


# --------------------------------------------------------------------------- #
# backend + refusal detection
# --------------------------------------------------------------------------- #
def detect_backend() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            return f"cuda-x{n}" if n > 1 else "cuda-x1"
    except Exception:
        pass
    if os.environ.get("KAGGLE_RUNTIME_TYPE", "").upper().startswith("TPU") or Path(
        "/dev/accel"
    ).exists():
        return "tpu-v3-8"
    return "cpu"


def parse_refusal(text: str) -> str | None:
    """Return 'gpu'|'tpu' if the output indicates a quota refusal, else None."""
    low = (text or "").lower()
    import re

    for pat in REFUSAL_PATTERNS:
        if re.search(pat, low):
            return "tpu" if "tpu" in low else "gpu"
    return None


def flip_pool(current: str) -> str:
    """State machine: RUNNING_GPU → RUNNING_TPU → WAITING_RESET (ARCH §8)."""
    order = ["RUNNING_GPU", "RUNNING_TPU", "WAITING_RESET"]
    if current not in order:
        return "IDLE"
    return order[min(order.index(current) + 1, len(order) - 1)]


# --------------------------------------------------------------------------- #
# run state (atomic, tiny)
# --------------------------------------------------------------------------- #
def read_state() -> dict:
    if STATE_FILE.is_file():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {"pool": "RUNNING_GPU", "step": 0, "tokens_seen": 0, "resumes": 0}


def write_state(st: dict) -> None:
    from troc.checkpoint import atomic_write_json

    WORK.mkdir(parents=True, exist_ok=True)
    atomic_write_json(STATE_FILE, st)


# --------------------------------------------------------------------------- #
# main — Phase 0 proves the plumbing with a synthetic loop
# --------------------------------------------------------------------------- #
def main() -> int:
    from troc.checkpoint import (
        CheckpointMeta,
        recover,
        save_checkpoint,
        sweep_stale_tmp,
        write_heartbeat,
    )
    from troc.config import ModelConfig

    backend = detect_backend()
    st = read_state()
    cfg = ModelConfig(name="troc-tiny", d_model=128, n_layers=4, n_heads=4,
                      n_kv_heads=2, head_dim=32, d_ff=256, window=64,
                      global_every=2)
    cfg.validate()

    sweep_stale_tmp(CKPT_ROOT)
    resumed = recover(CKPT_ROOT)
    if resumed:
        st["step"] = resumed[1].step
        st["tokens_seen"] = resumed[1].tokens_seen
        st["resumes"] = st.get("resumes", 0) + 1
        print(f"[resume] continuing from step {resumed[1].step} ({resumed[1].backend})")
    else:
        print("[resume] no checkpoint — starting fresh")

    # ---- Phase 1/2 TODO: real dataloader (packed shards from attached
    #      datasets) + TROC model + WSD optimizer. Until then we exercise the
    #      machinery with a synthetic loop that runs on CPU in seconds.
    try:
        import torch

        have_torch = True
    except Exception:
        have_torch = False

    t0 = time.time()
    last_hb = 0.0
    step = st["step"]
    for step in range(st["step"] + 1, st["step"] + 5):     # tiny synthetic loop
        # ---- train step placeholder ------------------------------------
        loss = 2.0 / step if have_torch else 2.0
        st["step"] = step
        st["tokens_seen"] = st.get("tokens_seen", 0) + 512

        # checkpoint every step in Phase 0 (production: every N + every T min)
        save_checkpoint(
            CKPT_ROOT / f"ckpt-{step:06d}",
            CheckpointMeta(step=step, tokens_seen=st["tokens_seen"],
                           config_hash=cfg.compute_hash(),
                           git_sha=os.environ.get("GITHUB_SHA", "local"),
                           backend=backend, loss=float(loss)),
            state={"model": None} if not have_torch else None,
        )

        if time.time() - last_hb >= HEARTBEAT_INTERVAL_S or step == st["step"]:
            write_heartbeat(HEARTBEAT, {
                "step": step, "loss": float(loss), "backend": backend,
                "pool": st["pool"], "tokens_seen": st["tokens_seen"],
                "config_hash": cfg.compute_hash(),
            })
            last_hb = time.time()
        time.sleep(0.05)

    write_state(st)
    print(f"[done] step={st['step']} backend={backend} pool={st['pool']} "
          f"wall={time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        # Quota refusal would surface here from kaggle-side calls in Phase 1;
        # a crash must still leave a parseable heartbeat for the teacher.
        try:
            from troc.checkpoint import write_heartbeat

            write_heartbeat(HEARTBEAT, {"error": traceback.format_exc()[-2000:],
                                       "backend": detect_backend()})
        except Exception:
            pass
        traceback.print_exc()
        raise SystemExit(1)
