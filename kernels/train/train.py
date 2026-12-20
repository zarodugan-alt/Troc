#!/usr/bin/env python3
"""TROC training kernel — Phase 2 real trainer (ARCH §8).

Safety machinery (proven in Phase 0, unchanged):
  * backend detection (cuda x2 / tpu / cpu)
  * quota-refusal parsing (Kaggle API never reports remaining quota)
  * atomic checkpoints + resume-with-offset (meta-last commit protocol)
  * metric heartbeat every 10 min (teacher reads partial runs)
  * WSD step bookkeeping

Training loop (new):
  * packed uint16 shards from the attached troc-corpus-v1 dataset
  * deterministic per-step batch sampling (seed+step) → identical resume
  * TROC-S (264.8M) or TROC-TINY (tests) via TROC_CONFIG
  * AdamW + WSD schedule (spike-verified defaults), bf16 autocast, grad clip
  * model-side z-loss already folded into loss by TROCTiny

Env:
  TROC_DATA      corpus dir containing pack_manifest.json + shards/
                 (default: /kaggle/input/troc-corpus-v1)
  TROC_CONFIG    troc_s (default) | tiny
  TROC_MAX_STEPS planned total for WSD decay (default 3000; quota-safe session)
  TROC_SEQ / TROC_BATCH   sequence length / batch size (defaults 2048 / 2)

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
# Slug of THIS kernel, stamped into the bundle by run_train*.sh. Kaggle gives
# every session an EMPTY /kaggle/working, so resuming across sessions needs
# the previous session's committed OUTPUT pulled back in — see
# _restore_prior_output(). "" (unbundled spike runs) = pull disabled.
TROC_KERNEL_SLUG = ""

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
MAX_STEPS = int(os.environ.get("TROC_MAX_STEPS", "3000"))
WARMUP = int(os.environ.get("TROC_WARMUP", "200"))
BASE_LR = float(os.environ.get("TROC_LR", "3e-4"))
CKPT_EVERY = int(os.environ.get("TROC_CKPT_EVERY", "100"))
STEPS_PER_SESSION = int(os.environ.get("TROC_STEPS_PER_SESSION", "3000"))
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
        return "tpu"      # v3-8 retired → Kaggle serves TpuV5E8; label generic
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
    """Kaggle delivers dataset subdirectories as zip archives — unpack once.

    Recursive: eval/<lang> may itself arrive as nested zips.
    """
    import zipfile

    changed = True
    while changed:
        changed = False
        for z in d.rglob("*.zip"):
            target = z.with_suffix("")
            if target.exists():
                continue
            print(f"[data] unpacking {z.relative_to(d)} → {target.name}/")
            zipfile.ZipFile(z).extractall(target)
            changed = True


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
        """input_ids/targets — pure function of (seed, step, rank).

        rank 0 keeps the legacy stream (SEED*1_000_003+step) so checkpoints
        trained before the TPU upgrade resume on identical data; other TPU
        replicas derive independent deterministic streams.
        """
        import bisect
        import numpy as np

        if rank == 0:
            rng = np.random.default_rng(SEED * 1_000_003 + step)
        else:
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


def eval_heldout(model, data_dir: Path, seq: int, max_tokens: int = 200_000) -> dict:
    """Per-language held-out ppl from eval/manifest.json (corpus v1.1+).

    Eval shards never appear in pack_manifest.json, so these tokens were
    never trained on. Cheap forward-only pass — run at session start (state
    of the resumed checkpoint) and at completion.
    """
    import math

    import numpy as np
    import torch

    man_path = data_dir / "eval" / "manifest.json"
    if not man_path.is_file():
        # Kaggle zips subdirs; depending on layout the manifest can land at
        # eval/manifest.json OR eval/eval/manifest.json — search for it.
        cands = [p for p in data_dir.rglob("manifest.json")
                 if p.name == "manifest.json"]
        if not cands:
            contents = ([p.name for p in sorted(data_dir.iterdir())][:12]
                        if data_dir.is_dir() else "<missing dir>")
            print(f"EVAL_SKIP: no eval/manifest.json under {data_dir} "
                  f"(contents: {contents})", flush=True)
            return {}
        man_path = cands[0]
    base = man_path.parent
    print(f"[eval] manifest at {man_path}", flush=True)
    man = json.loads(man_path.read_text())
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    out: dict = {}
    with torch.no_grad():
        for e in man["shards"]:
            total_nll, total_tok = 0.0, 0
            paths = sorted((base / e["shards_dir"]).glob("*.bin"))
            for p in paths:
                if total_tok >= max_tokens:
                    break
                arr = np.memmap(p, dtype=np.dtype(man["dtype"]), mode="r")
                n = (len(arr) // seq) * seq
                if n < seq:
                    continue
                blocks = arr[:n].reshape(-1, seq)
                for i in range(0, len(blocks), 8):
                    if total_tok >= max_tokens:
                        break
                    x = torch.from_numpy(
                        np.asarray(blocks[i: i + 8], dtype="int64")
                    ).to(device)
                    loss = model(x, targets=x)["loss"]
                    n_tok = x.shape[0] * (seq - 1)
                    total_nll += float(loss) * n_tok
                    total_tok += n_tok
            if total_tok:
                nll = total_nll / total_tok
                out[e["lang"]] = {
                    "tokens": total_tok,
                    "nll": round(nll, 5),
                    "ppl": round(math.exp(min(nll, 50.0)), 3),
                }
    if was_training:
        model.train()
    return out


def _emit_eval(tag: str, step: int, held: dict) -> None:
    if held:
        brief = " ".join(f"{k}={v['ppl']}" for k, v in sorted(held.items()))
        payload = json.dumps(
            {"when": tag, "step": step, "langs": held, "brief": brief},
            separators=(",", ":"),
        )
        print(f"EVAL_PPL_JSON:{payload}", flush=True)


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
def plan_total_steps(step0: int, max_steps: int, per_session: int) -> int:
    """Auto-continue: once a resume starts AT/BEYOND the old total, extend the
    plan by another session-sized chunk. Keeps WSD decay always ahead of the
    current step (no mid-decade re-entry, no LR jump on continuation runs)."""
    if per_session > 0 and step0 >= max_steps:
        return step0 + per_session
    return max_steps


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
    """TROC1 for TROC_CONFIG=troc1 (MLA/MTP/MoE), else the TROCTiny dense."""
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
    """No-op autocast context (name unique vs bundled troc modules)."""

    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def sample_text(model, prompt_ids: list[int], device, amp_ctx,
                max_new: int = 80, temperature: float = 0.8,
                seed: int = SEED) -> list[int]:
    """Sample a continuation from `prompt_ids` (deliverable: generated text).

    Cache-free full re-forward each step — works for TROCTiny and TROC1
    alike, on CPU/CUDA/TPU. Reserved rows (< RESERVED) are never sampled;
    EOS_ID stays available as the stop token. Deterministic under `seed`.
    """
    import torch

    from troc.config import EOS_ID, RESERVED

    was_training = model.training
    model.eval()
    gen: list[int] = []
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    with torch.no_grad():
        seq = list(prompt_ids)
        for _ in range(max_new):
            x = torch.tensor([seq], dtype=torch.long, device=device)
            with amp_ctx():
                logits = model(x)["logits"][0, -1].float()   # (V,)
            raw = logits.clone()
            logits[:RESERVED] = -float("inf")     # no reserved specials
            logits[EOS_ID] = raw[EOS_ID]          # …except EOS as stop
            if temperature and temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                nid = int(torch.multinomial(probs.cpu(), 1,
                                            generator=g).item())
            else:
                nid = int(torch.argmax(logits).item())
            if nid == EOS_ID:
                break
            gen.append(nid)
            seq.append(nid)
    if was_training:
        model.train()
    return gen


def train_loop(backend: str, rank: int = 0) -> int:
    """The actual training loop — runs on CPU/CUDA directly, and once per
    XLA device when spawned by main() on a TPU VM.

    TPU specifics (torch_xla 2.9, verified against its source):
      * model replicated on every device; ShardPool.batch(step, rank) gives
        each replica a deterministic stream (rank 0 = legacy stream);
      * grads mean-reduced across replicas BEFORE clipping (zero-filled for
        locally-unused params so every rank all_reduces the SAME list);
      * bf16 autocast via torch_xla.amp (TPU supports bf16 only);
      * heartbeat/state/checkpoints/eval written by rank 0 only; XLA
        tensors go through xm.save() (CPU copy) before the meta-last
        commit protocol.
    """
    global MAX_STEPS
    import torch

    from troc.checkpoint import (
        CheckpointMeta,
        load_state,
        publish_flat_checkpoint,
        recover,
        save_checkpoint,
        sweep_stale_tmp,
        write_heartbeat,
    )

    is_tpu = backend.startswith("tpu")
    device = None
    world = 1
    data_parallel = False
    if backend.startswith("cuda") and torch.cuda.is_available():
        cuda_count = torch.cuda.device_count()
        if cuda_count > 1 and BATCH >= cuda_count:
            # DataParallel scatters the configured batch across both Kaggle T4s.
            world = cuda_count
            data_parallel = True
        elif cuda_count > 1 and rank == 0:
            print(f"[cuda] found {cuda_count} GPUs but batch={BATCH}; "
                  "need at least one row/GPU, using cuda:0 only", flush=True)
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
    pool = ShardPool(data_dir)
    cfg = build_config(pool.vocab_size)
    if rank == 0:
        print(f"[data] {data_dir} · {pool.total_tokens} tokens · "
              f"{len(pool.shards)} shards · vocab {pool.vocab_size}")
        print(f"[config] {cfg.name} d={cfg.d_model} L={cfg.n_layers} "
              f"backend={backend} seq={SEQ} batch={BATCH} "
              f"world={world} global_batch={BATCH if data_parallel else BATCH * world}")

    sweep_stale_tmp(CKPT_ROOT)

    model = build_model(cfg)
    model.grad_checkpoint = os.environ.get("TROC_CKPT", "1") != "0"
    if device is None:
        if torch.cuda.is_available():
            model = model.cuda()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        model = model.to(device)

    train_model = model
    if data_parallel:
        class _LossOnly(torch.nn.Module):
            def __init__(self, backbone):
                super().__init__()
                self.backbone = backbone

            def forward(self, input_ids):
                return self.backbone(input_ids, targets=input_ids)["loss"]

        train_model = torch.nn.DataParallel(
            _LossOnly(model), device_ids=list(range(world)), output_device=0)
    if rank == 0:
        print(f"[model] device={device.type} "
              f"data_parallel={data_parallel} devices={world} "
              f"grad_ckpt={model.grad_checkpoint} "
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

    MAX_STEPS = plan_total_steps(step0, MAX_STEPS, STEPS_PER_SESSION)
    if step0 and rank == 0:
        print(f"[plan] resume step={step0} → training on to {MAX_STEPS} "
              f"(+{STEPS_PER_SESSION}/session)", flush=True)

    # held-out ppl of whatever weights we have RIGHT NOW (random-init on a
    # fresh run = baseline; resumed = state after the last session).
    # Rank 0 only — eval must not desync replica bookkeeping.
    held_start: dict = {}
    if rank == 0:
        held_start = eval_heldout(model, data_dir, SEQ)
        _emit_eval("start", step0, held_start)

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
        # enabled=False is a no-op on CPU (pre-TPU behaviour preserved)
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

        # Model contract (HF-style): targets are ALIGNED with inputs and
        # the model applies the shift itself (logits[:-1] vs targets[1:]).
        # Passing a pre-shifted y here would DOUBLE-shift the labels.
        # Per-rank streams: global batch = world × BATCH rows.
        inputs, _targets = pool.batch(step, rank=rank)
        x = torch.tensor(inputs, dtype=torch.long)
        if device.type in ("cuda", "xla"):
            x = x.to(device)

        with amp_ctx():
            if data_parallel:
                # The loss-only wrapper avoids gathering full [B,T,V] logits
                # from each GPU onto device 0 during the training forward.
                loss = train_model(x).mean()
            else:
                out = train_model(x, targets=x)
                loss = out["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if is_tpu and world > 1:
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
            global_batch = BATCH if data_parallel else world * BATCH
            st["tokens_seen"] = st.get("tokens_seen", 0) + global_batch * SEQ
            last_loss = float(loss.detach())

            if step % LOG_EVERY == 0 or step == 1:
                lv = last_loss
                loss_history.append([step, round(lv, 5)])
                dt = time.time() - t_start
                tok_s = (st["tokens_seen"] - tokens_start) / max(dt, 1e-9)
                mem = (torch.cuda.max_memory_allocated() / 1e9
                       if torch.cuda.is_available() else 0.0)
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
                # Kaggle output retrieval has returned no nested files across
                # sessions; mirror the latest committed pair at /kaggle/working
                # root so it is included by output collectors that skip dirs.
                publish_flat_checkpoint(ckpt_path, WORK)
                # prune old checkpoints: keep the two newest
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
    # final held-out check — improvement vs session start is the story
    held_end = eval_heldout(model, data_dir, SEQ)
    _emit_eval("end", MAX_STEPS, held_end)
    metrics["heldout_ppl"] = {"start": held_start, "end": held_end}

    # sample text from the just-trained weights (deliverable: generated
    # text each session — one line the workflows surface as an annotation)
    try:
        tok_path = data_dir / "tokenizer.model"
        if not tok_path.is_file():
            print("GEN_SKIP: no tokenizer.model under data_dir", flush=True)
        else:
            try:
                import sentencepiece as spm
            except ImportError:
                # Kaggle images don't ship sentencepiece; internet is on for
                # the kernel — install once, then retry (GEN must not be a
                # silent no-op).
                import subprocess as _sp
                import sys as _sys
                _sp.run([_sys.executable, "-m", "pip", "install", "-q",
                        "sentencepiece"], check=False, timeout=300)
                import sentencepiece as spm

            # NOTE: use RESERVED directly — the bundle strips `from troc.…
            # import …` lines, so an aliased _RES is undefined in the pushed
            # kernel (NameError → GEN_FAILED; local runs import it fine).
            from troc.config import RESERVED

            sp_tok = spm.SentencePieceProcessor()
            sp_tok.load(str(tok_path))
            gen_len = int(os.environ.get("TROC_GEN_LEN", "80"))
            gens = []
            for prompt in ("The history of Nepal",
                           "In machine learning, a transformer"):
                pid = [RESERVED + i for i in sp_tok.encode(prompt, out_type=int)]
                got = sample_text(model, pid, device, amp_ctx,
                                  max_new=gen_len, temperature=0.8)
                text = sp_tok.decode([i - RESERVED for i in got]) if got else ""
                gens.append({"prompt": prompt, "gen": text})
            print("GEN_JSON:" + json.dumps(gens, ensure_ascii=False,
                                           separators=(",", ":")),
                  flush=True)
    except Exception as exc:
        detail = " ".join(str(exc).split())
        print(f"GEN_FAILED: {type(exc).__name__}: {detail}", flush=True)
        print("GEN_TRACEBACK: " + traceback.format_exc()[-2000:].replace("\n", " | "),
              flush=True)

    from troc.checkpoint import atomic_write_json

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

    # phone artifact: ONNX float + int8 from the just-trained weights.
    # LAST for a reason: metrics/heartbeat/state are already on disk, so a
    # worst-case export OOM can never take the session's results with it.
    # (run_train*.sh surfaces EDGE_JSON / EDGE_FAILED as annotations.)
    try:
        if os.environ.get("TROC_EXPORT_ONNX", "1") != "0":
            from troc.export import export_edge
            _estats = export_edge(model, cfg, WORK / "edge", seq=SEQ,
                                  batch=1, int8=True, check=True)
            print("EDGE_JSON:" + json.dumps(_estats, separators=(",", ":")),
                  flush=True)
    except Exception as exc:
        # Keep the cause on a single surfaced line; the shell annotation path
        # splits log records and previously lost most of the traceback.
        detail = " ".join(str(exc).split())
        print(f"EDGE_FAILED: {type(exc).__name__}: {detail}", flush=True)
        print("EDGE_TRACEBACK: " + traceback.format_exc()[-2000:].replace("\n", " | "),
              flush=True)
    return 0


def _tpu_worker(rank: int, backend: str) -> None:
    """One process per XLA device — xmp.spawn entry point."""
    try:
        train_loop(backend, rank=rank)
    except Exception:
        import traceback

        traceback.print_exc()
        try:
            from troc.checkpoint import write_heartbeat as _wh
            _wh(HEARTBEAT, {
                "error": traceback.format_exc()[-2000:],
                "backend": detect_backend(), "rank": rank,
            })
        except Exception:
            pass
        raise


def _restore_prior_output() -> None:
    """Pull the previous session's committed kernel output so recover() can
    resume. Why this exists: a Kaggle session starts with an EMPTY
    /kaggle/working — checkpoints only come back if we fetch them (the old
    line's "working persists per-kernel" assumption was wrong: every session
    reported plan [0,2000]). Runs ONCE in main() before any spawn, so the
    multi-rank workers never race the download. Best-effort by design: the
    first-ever run has no output yet, and a pull failure must degrade to a
    fresh start, never kill the session."""
    if not Path("/kaggle").exists():
        return                                   # local smoke / unit test
    slug = TROC_KERNEL_SLUG or os.environ.get("TROC_KERNEL_SLUG", "")
    if not slug:
        return                                   # unbundled push (spike)
    from troc.checkpoint import recover
    if recover(CKPT_ROOT) is not None:
        return                                   # local checkpoint already good
    import subprocess
    print(f"[restore] no local checkpoint — pulling prior output of {slug}",
          flush=True)
    try:
        r = subprocess.run(
            ["kaggle", "kernels", "output", slug, "-p", str(WORK)],
            capture_output=True, text=True, timeout=1500)
        tail = ((r.stdout or "") + (r.stderr or ""))[-300:].replace("\n", " ")
        print(f"[restore] pull rc={r.returncode} … {tail}", flush=True)
        # First materialize step-stamped root files for output collectors that
        # flatten or omit nested checkpoint directories, then inventory both.
        flat_steps = restore_flat_checkpoints(WORK, CKPT_ROOT)
        top = sorted(p.name for p in WORK.iterdir())[:40]
        print(f"[restore] flat checkpoint steps={flat_steps}", flush=True)
        print(f"[restore] working now: {top} · ckpt_root="
              f"{CKPT_ROOT.is_dir()} {sorted(p.name for p in CKPT_ROOT.iterdir())[:6] if CKPT_ROOT.is_dir() else []}",
              flush=True)
    except Exception as exc:
        print(f"[restore] pull failed ({exc}) — starting fresh", flush=True)


def main() -> int:
    backend = detect_backend()
    _restore_prior_output()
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
