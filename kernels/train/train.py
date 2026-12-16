#!/usr/bin/env python3
"""TROC training kernel — Phase 2 real trainer (ARCH §8).

Safety machinery (proven in Phase 0, unchanged):
  * backend detection (cuda x2 / tpu / cpu)
  * quota-refusal parsing (`kaggle quota` reports exact hours; refusal
    parsing kept as fallback for older CLIs)
  * atomic checkpoints + resume-with-offset (meta-last commit protocol)
  * metric heartbeat every 10 min (teacher reads partial runs)
  * WSD step bookkeeping

Training loop (new):
  * packed uint16 shards from the attached troc-corpus-v1 dataset
  * deterministic per-step batch sampling (seed+step+rank) → identical
    resume; TPU = one replicated model per device, per-rank data streams,
    mean-reduced grads (torch_xla), rank-0-only writers
  * TROC-S (264.8M) / TROC-TINY (tests) / TROC1-mid (~372M, TPU) via
    TROC_CONFIG
  * AdamW + WSD schedule (spike-verified defaults), bf16 autocast, grad clip
  * model-side z-loss already folded into loss by TROCTiny / TROC1

Env:
  TROC_DATA      corpus dir containing pack_manifest.json + shards/
                 (default: /kaggle/input/troc-corpus-v1)
  TROC_CONFIG    troc_s (default) | tiny | troc1
  TROC_MAX_STEPS planned total for WSD decay (default 2000)
  TROC_SEQ / TROC_BATCH   sequence length / batch size (defaults 2048 / 2)
                 (TROC_BATCH is PER-RANK on TPU: global = TPU cores × batch)
  TROC_AMP       bf16 (default) | fp16 (CUDA only) | off
  TROC_TPUSINGLE 1 = run one process even on a TPU VM (debug)

Outputs: checkpoints under WORK/checkpoints, heartbeat.json, run_state.json,
train_metrics.json (loss curve + throughput) — all in /kaggle/working.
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
STATE_FILE = WORK / "run_state.json"
METRICS_FILE = WORK / "train_metrics.json"

HEARTBEAT_INTERVAL_S = 600                    # 10 minutes (ARCH §8)
REFUSAL_PATTERNS = [
    "maximum weekly gpu quota",
    "maximum weekly tpu quota",
    "quota.*reached",
    "exceeded your current quota",
]

# reduce CUDA fragmentation (read by PyTorch at first CUDA allocation)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# training knobs (env-overridable)
SEQ = int(os.environ.get("TROC_SEQ", "2048"))
BATCH = int(os.environ.get("TROC_BATCH", "2"))
MAX_STEPS = int(os.environ.get("TROC_MAX_STEPS", "2000"))
WARMUP = int(os.environ.get("TROC_WARMUP", "200"))
BASE_LR = float(os.environ.get("TROC_LR", "3e-4"))
CKPT_EVERY = int(os.environ.get("TROC_CKPT_EVERY", "100"))
LOG_EVERY = int(os.environ.get("TROC_LOG_EVERY", "10"))
SEED = int(os.environ.get("TROC_SEED", "13"))


# --------------------------------------------------------------------------- #
# backend + refusal detection  (Phase 0 machinery — unchanged)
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
        return "tpu"      # v3-8 retired → Kaggle serves TpuV5E8; label stays generic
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
# data: packed uint16 shards → deterministic batches
# --------------------------------------------------------------------------- #
def _unpack_zips(d: Path) -> None:
    """Kaggle delivers dataset subdirectories as zip archives — unpack once."""
    import zipfile

    for z in d.glob("*.zip"):
        target = d / z.stem
        if not target.exists():
            print(f"[data] unpacking {z.name} → {target.name}/")
            zipfile.ZipFile(z).extractall(target)


def find_data_dir() -> Path:
    env = os.environ.get("TROC_DATA")
    if env:
        return Path(env)
    if Path("/kaggle/input").exists():
        roots = sorted({p.parent for p in Path("/kaggle/input").rglob("pack_manifest.json")})
        if roots:
            d = roots[0]
            _unpack_zips(d)
            print(f"[data] found corpus at {d}")
            return d
        listing = []
        for p in sorted(Path("/kaggle/input").iterdir()):
            listing.append(str(p) + ("/" if p.is_dir() else ""))
        raise FileNotFoundError(
            "pack_manifest.json not under /kaggle/input — contents: "
            + ", ".join(listing)
        )
    for cand in (Path("data/corpus"),):
        if (cand / "pack_manifest.json").is_file():
            return cand
    raise FileNotFoundError(
        "pack_manifest.json not found — attach troc-corpus-v1 or set TROC_DATA"
    )


class ShardPool:
    """Cumulative token index over packed shards; deterministic per-step draws."""

    def __init__(self, data_dir: Path):
        self.dir = data_dir
        man = json.loads((data_dir / "pack_manifest.json").read_text())
        self.dtype = man["dtype"]
        self.vocab_size = man["vocab_size"]
        self.shards = man["shards"]
        self.cum: list[int] = []
        total = 0
        for s in self.shards:
            total += s["tokens"]
            self.cum.append(total)
        self.total_tokens = total
        self._maps: dict[str, object] = {}

    def _load(self, name: str):
        import numpy as np

        if name not in self._maps:
            path = self.dir / "shards" / name
            if not path.is_file():
                path = self.dir / name
            if not path.is_file():
                hits = list(self.dir.rglob(name))
                if not hits:
                    raise FileNotFoundError(
                        f"shard {name} not found under {self.dir} "
                        f"(contents: {[str(x) for x in self.dir.iterdir()]})"
                    )
                path = hits[0]
            self._maps[name] = np.memmap(
                path, dtype=np.dtype(self.dtype), mode="r"
            )
        return self._maps[name]

    def batch(self, step: int, rank: int = 0) -> tuple[list[int], list[int]]:
        """input_ids/targets for one step — pure function of (seed, step, rank).

        Each TPU replica draws its own deterministic stream, so the global
        batch (world × BATCH rows) is reproducible across resumes.
        """
        import bisect
        import numpy as np

        rng = np.random.default_rng([SEED, step, rank])
        xs: list[list[int]] = []
        for _ in range(BATCH):
            off = int(rng.integers(0, max(1, self.total_tokens - SEQ - 1)))
            si = bisect.bisect_right(self.cum, off)
            shard_off = off - (self.cum[si - 1] if si else 0)
            arr = self._load(self.shards[si]["path"])
            if shard_off + SEQ + 1 > len(arr):
                shard_off = max(0, len(arr) - SEQ - 1)
            seg = arr[shard_off: shard_off + SEQ + 1].astype("int64").tolist()
            if len(seg) < SEQ + 1:
                seg = seg + [1] * (SEQ + 1 - len(seg))   # pad with EOS_ID
            xs.append(seg)
        inputs = [row[:-1] for row in xs]
        targets = [row[1:] for row in xs]
        return inputs, targets


# --------------------------------------------------------------------------- #
# WSD schedule (warmup → stable → linear decay; ARCH §6)
# --------------------------------------------------------------------------- #
def wsd_lr(step: int, warmup: int, total: int, base_lr: float,
           min_ratio: float = 0.1) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    decay_start = int(total * 0.9)
    if step < decay_start or total <= warmup:
        return base_lr
    # reach exactly min_ratio·base at the final step
    t = (step - decay_start) / max(1, total - 1 - decay_start)
    t = min(1.0, max(0.0, t))
    return base_lr * (1 - t) + base_lr * min_ratio * t


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_config(pool_vocab: int):
    from troc.model import tiny_config, troc_s_config

    which = os.environ.get("TROC_CONFIG", "troc_s")
    if which == "tiny":
        cfg = tiny_config(vocab_size=pool_vocab)
    elif which == "troc1":
        from troc.backbone import troc1_config
        cfg = troc1_config(vocab_size=pool_vocab)
    else:
        cfg = troc_s_config(vocab_size=pool_vocab)
    cfg.validate()
    return cfg


def build_model(cfg):
    """TROC1 for TROC_CONFIG=troc1 (MLA/MTP/…), else the TROCTiny reference."""
    if os.environ.get("TROC_CONFIG", "troc_s") == "troc1":
        from troc.backbone import TROC1
        return TROC1(cfg)
    from troc.model import TROCTiny
    return TROCTiny(cfg)


def _to_cpu(o):
    """Recursively move tensors to CPU — XLA tensors cannot be torch.save'd."""
    import torch

    if isinstance(o, torch.Tensor):
        return o.detach().cpu()
    if isinstance(o, dict):
        return {k: _to_cpu(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_to_cpu(v) for v in o]
    if isinstance(o, tuple):
        return tuple(_to_cpu(v) for v in o)
    return o


class _NoAmp:
    """null-context for backends without autocast (name unique vs bundle)."""

    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def train_loop(backend: str, rank: int = 0) -> int:
    """The actual training loop — runs on CPU/CUDA directly, and once per
    XLA device when spawned by main() on a TPU VM.

    TPU specifics (verified against torch_xla 2.9):
      * model replicated on every device; ShardPool.batch(step, rank) gives
        each replica a deterministic stream → reproducible global batch;
      * grads mean-reduced across replicas BEFORE clipping (zero-filled for
        locally-unused params so every rank reduces the SAME list);
      * bf16 autocast via torch_xla.amp (TPU supports bf16 only);
      * heartbeat/state/checkpoints written by rank 0 only; XLA tensors go
        through xm.save() (CPU copy) before torch.save's protocol.
    """
    import torch

    from troc.checkpoint import (
        CheckpointMeta,
        atomic_write_json,
        load_state,
        recover,
        save_checkpoint,
        sweep_stale_tmp,
        write_heartbeat,
    )

    is_tpu = backend.startswith("tpu")
    device = None
    world = 1
    xm = None
    xla_amp = None
    if is_tpu:
        import torch_xla.core.xla_model as _xm
        import torch_xla.runtime as _xr

        xm = _xm
        device = xm.xla_device()
        world = _xr.world_size()
        try:
            from torch_xla import amp as _xla_amp  # torch_xla.amp.autocast
            xla_amp = _xla_amp
        except Exception as exc:  # pragma: no cover - very old torch_xla
            print(f"[tpu] torch_xla.amp unavailable ({exc}); running fp32")

    st = read_state()
    if is_tpu:
        st["pool"] = "RUNNING_TPU"
    data_dir = find_data_dir()
    pool = ShardPool(data_dir)          # raises if pack_manifest.json missing
    cfg = build_config(pool.vocab_size)
    if rank == 0:
        print(f"[data] {data_dir} · {pool.total_tokens} tokens · "
              f"{len(pool.shards)} shards · vocab {pool.vocab_size}")
        print(f"[config] {cfg.name} d={cfg.d_model} L={cfg.n_layers} "
              f"backend={backend} seq={SEQ} batch={BATCH} "
              f"world={world} global_batch={BATCH * world}")

    if rank == 0:
        sweep_stale_tmp(CKPT_ROOT)

    model = build_model(cfg)
    model.grad_checkpoint = os.environ.get("TROC_CKPT", "1") != "0"
    if device is None:
        if torch.cuda.is_available():
            model = model.cuda()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        model = model.to(device)
    if rank == 0:
        print(f"[model] device={device.type} grad_ckpt={model.grad_checkpoint} "
              f"params={sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=BASE_LR,
                            betas=(0.9, 0.95), weight_decay=0.1)

    # ALL replicas load the same committed checkpoint (identical weights
    # required before the first all-reduce).
    resumed = recover(CKPT_ROOT)
    step0 = 0
    if resumed:
        ckpt_path, meta = resumed
        state = load_state(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])   # casts state onto param device
        step0 = meta.step
        st["step"] = meta.step
        st["tokens_seen"] = meta.tokens_seen
        st["resumes"] = st.get("resumes", 0) + 1
        if rank == 0:
            print(f"[resume] step {meta.step} tokens {meta.tokens_seen} "
                  f"backend {meta.backend}")
    elif rank == 0:
        print("[resume] no checkpoint — starting fresh")

    use_amp = (backend.startswith("cuda")
               and os.environ.get("TROC_AMP", "bf16") != "off")
    amp_dtype = (torch.bfloat16
                 if os.environ.get("TROC_AMP", "bf16") == "bf16"
                 else torch.float16)

    def amp_ctx():
        if is_tpu:
            if xla_amp is not None and os.environ.get("TROC_AMP", "bf16") != "off":
                # TPU autocast asserts dtype=bfloat16 — fp16 unsupported.
                return xla_amp.autocast(device, dtype=torch.bfloat16)
            return _NoAmp()
        # enabled=False is a no-op on CPU (matches pre-TPU behaviour)
        return torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp)

    loss_history: list[list[float]] = []
    last_loss: float | None = None
    t_start = time.time()
    tokens_start = st.get("tokens_seen", 0)
    last_hb = 0.0
    last_ckpt_t = t_start

    model.train()
    for step in range(step0 + 1, MAX_STEPS + 1):
        lr = wsd_lr(step, WARMUP, MAX_STEPS, BASE_LR)
        for g in opt.param_groups:
            g["lr"] = lr

        # targets == input_ids: models shift inside forward (ARCH §7
        # next-token) — a pre-shifted pair trains on t+2. NEVER reintroduce.
        inputs, _targets = pool.batch(step, rank=rank)
        x = torch.tensor(inputs, dtype=torch.long)
        if device.type in ("cuda", "xla"):
            x = x.to(device)

        with amp_ctx():
            out = model(x, targets=x)
        loss = out["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if world > 1:
            # Data-parallel mean gradient. Zero-fill local non-grads (an
            # expert unused by this rank's rows) so EVERY rank all_reduces
            # an identical, ordered tensor list — mismatched lists would
            # corrupt/hang the collective.
            for p in model.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            xm.all_reduce(xm.REDUCE_SUM,
                          [p.grad for p in model.parameters()],
                          scale=1.0 / world)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if is_tpu:
            xm.mark_step()

        if rank == 0:
            st["step"] = step
            st["tokens_seen"] = st.get("tokens_seen", 0) + world * BATCH * SEQ
            last_loss = float(loss.detach())

            if step % LOG_EVERY == 0 or step == 1:
                lv = last_loss
                loss_history.append([step, round(lv, 5)])
                dt = time.time() - t_start
                tok_s = (st["tokens_seen"] - tokens_start) / max(dt, 1e-9)
                mem = (torch.cuda.max_memory_allocated() / 1e9
                       if device.type == "cuda" else 0.0)
                print(f"step={step} loss={lv:.4f} lr={lr:.2e} "
                      f"tok/s={tok_s:.0f} vram={mem:.2f}GB", flush=True)

            now = time.time()
            if step % CKPT_EVERY == 0 or now - last_ckpt_t >= 1800:
                state = {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "config": cfg.to_dict(),
                }
                cmeta = CheckpointMeta(
                    step=step,
                    tokens_seen=st["tokens_seen"],
                    config_hash=cfg.compute_hash(),
                    git_sha=os.environ.get("GITHUB_SHA", "local"),
                    backend=backend,
                    loss=float(loss.detach()),
                )
                ckpt_path = CKPT_ROOT / f"ckpt-{step:07d}"
                if is_tpu:
                    # XLA tensors can't be torch.save'd: xm.save copies to
                    # CPU into the same state.tmp→state.pt protocol, then
                    # save_checkpoint(state=None) writes meta LAST (commit).
                    xm.save(_to_cpu(state), str(ckpt_path / "state.tmp"))
                    os.replace(ckpt_path / "state.tmp", ckpt_path / "state.pt")
                    save_checkpoint(ckpt_path, cmeta, state=None)
                else:
                    save_checkpoint(ckpt_path, cmeta, state=state)
                _prune_ckpts(keep=2)
                last_ckpt_t = now

            if now - last_hb >= HEARTBEAT_INTERVAL_S:
                write_heartbeat(HEARTBEAT, {
                    "step": step,
                    "loss": float(loss.detach()),
                    "backend": backend,
                    "pool": st["pool"],
                    "tokens_seen": st["tokens_seen"],
                    "config_hash": cfg.compute_hash(),
                    "lr": lr,
                })
                write_state(st)
                last_hb = now

    # ---- final artifacts (rank 0 only) ------------------------------------- #
    if rank != 0:
        return 0
    wall = time.time() - t_start
    metrics = {
        "config": cfg.to_dict(),
        "backend": backend,
        "world": world,
        "steps": [step0, MAX_STEPS],
        "tokens_seen": st["tokens_seen"],
        "wall_seconds": round(wall, 1),
        "tokens_per_s": round((st["tokens_seen"] - tokens_start)
                              / max(wall, 1e-9), 1),
        "loss_history": loss_history[-200:],
        "final_loss": last_loss,
        "torch": torch.__version__,
        "seq": SEQ,
        "batch": BATCH,
        "base_lr": BASE_LR,
        "warmup": WARMUP,
    }
    atomic_write_json(METRICS_FILE, metrics)
    # single-line metrics for run_train.sh → GitHub annotation
    compact = {k: metrics[k] for k in (
        "backend", "world", "steps", "tokens_seen", "wall_seconds",
        "tokens_per_s", "final_loss", "seq", "batch", "base_lr")}
    compact["loss_tail"] = metrics["loss_history"][-30:]
    print("TRAIN_METRICS_JSON:" + json.dumps(compact, separators=(",", ":")))
    write_heartbeat(HEARTBEAT, {
        "step": MAX_STEPS, "loss": metrics["final_loss"], "backend": backend,
        "pool": st["pool"], "tokens_seen": st["tokens_seen"],
        "config_hash": cfg.compute_hash(), "status": "complete",
    })
    write_state(st)
    print(f"[done] step={MAX_STEPS} loss={metrics['final_loss']} "
          f"tok/s={metrics['tokens_per_s']} wall={wall:.0f}s")
    return 0


def _tpu_worker(rank: int, backend: str) -> None:
    """One process per XLA device — xmp.spawn entry point."""
    try:
        train_loop(backend, rank=rank)
    except Exception:
        import traceback

        traceback.print_exc()
        try:
            write_heartbeat(
                f"FAILED rank={rank}: {traceback.format_exc()[-500:]}")
        except Exception:
            pass
        raise


def main() -> int:
    backend = detect_backend()
    if backend.startswith("tpu") and os.environ.get("TROC_TPUSINGLE") != "1":
        try:
            import torch_xla.distributed.xla_multiprocessing as xmp
        except ImportError as exc:
            print(f"[tpu] torch_xla not importable ({exc}); "
                  "single-process fallback")
            return train_loop(backend)
        print("[tpu] spawning one worker per XLA device")
        # torch_xla 2.x: nprocs must be 1 or None (None = all devices).
        xmp.spawn(_tpu_worker, args=(backend,), start_method="spawn")
        return 0
    return train_loop(backend)


def _prune_ckpts(keep: int = 2) -> None:
    if not CKPT_ROOT.is_dir():
        return
    ckpts = sorted(p for p in CKPT_ROOT.iterdir()
                   if p.is_dir() and p.name.startswith("ckpt-"))
    for old in ckpts[:-keep]:
        for f in old.iterdir():
            f.unlink()
        old.rmdir()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        try:
            from troc.checkpoint import write_heartbeat

            write_heartbeat(HEARTBEAT, {"error": traceback.format_exc()[-2000:],
                                       "backend": detect_backend()})
        except Exception:
            pass
        traceback.print_exc()
        raise SystemExit(1)
