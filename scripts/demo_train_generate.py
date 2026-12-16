#!/usr/bin/env python3
"""End-to-end proof the TROC-1 model actually runs: build a corpus from this
repository's own text with the repo's real data pipeline (SentencePiece +
packed uint16 shards), train a small TROC1, save an atomic checkpoint,
resume it, and generate text with the KV-cached decode.

usage: python scripts/demo_train_generate.py [steps]

Defaults: 300 steps, B=2 x T=128 on CPU (~1 min). Prints the loss curve,
resume check, and the generated continuation.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn.functional as F

from troc.backbone import TROC1, troc_m_config
from troc.checkpoint import (
    CheckpointMeta,
    load_state,
    recover,
    save_checkpoint,
)
from troc.config import RESERVED
from troc.data.pack import (
    encode_doc,
    load_tokenizer,
    pack_sequences,
    train_tokenizer,
    vocab_size_for,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "demo_corpus"
CKPT = ROOT / "data" / "demo_ckpt"
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
B, T = 2, 128
SEED = 13


def log(msg: str) -> None:
    print(msg, flush=True)


def collect_texts() -> list[str]:
    """License-safe corpus: this repo's own docs + code (skip vendored dirs)."""
    skip = {".git", ".venv", "data", "node_modules", "__pycache__"}
    texts = []
    for pat in ("*.md", "*.py", "*.yaml", "*.yml"):
        for p in sorted(ROOT.rglob(pat)):
            if any(part in skip for part in p.parts):
                continue
            t = p.read_text(encoding="utf-8", errors="replace")
            if len(t) > 500:                       # drop trivial stubs
                texts.append(t)
    return texts


def main() -> int:
    t_start = time.time()

    # ---- 1. corpus → tokenizer → packed shards (repo pipeline) ---------- #
    texts = collect_texts()
    log(f"[data] {len(texts)} documents from repo text")
    DATA.mkdir(parents=True, exist_ok=True)
    tok_prefix = DATA / "tokenizer"
    train_tokenizer(iter(texts), tok_prefix, vocab_size=400)
    sp = load_tokenizer(str(tok_prefix) + ".model")
    vocab = vocab_size_for(sp)
    log(f"[data] SentencePiece vocab={sp.get_piece_size()} → model vocab={vocab}")

    shards_dir = DATA / "shards"
    if not (DATA / "pack_manifest.json").is_file():
        manifest = pack_sequences(
            (encode_doc(sp, t) for t in texts), shards_dir, vocab,
            shard_tokens=1 << 20,
        )
        log(f"[data] packed {manifest['total_tokens']} tokens, "
            f"{manifest['num_shards']} shard(s)")
    man = json.loads((DATA / "pack_manifest.json").read_text())
    shard = np.memmap(shards_dir / man["shards"][0]["path"],
                      dtype=np.dtype(man["dtype"]), mode="r")
    log(f"[data] shard: {len(shard):,} tokens")

    # ---- 2. model + optimizer ------------------------------------------- #
    cfg = troc_m_config(
        name="troc-demo",
        d_model=128, n_layers=6, n_heads=4, n_kv_heads=2, head_dim=32,
        d_ff=256, window=64, vocab_size=vocab, cond_dim=16,
        n_experts=8, expert_d_ff=48, shared_d_ff=96,
        mla_latent_dim=64, chunk_size=16, mtp_heads=1, logit_softcap=20.0,
    )
    model = TROC1(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                            betas=(0.9, 0.95), weight_decay=0.1)
    log(f"[model] {cfg.name}: {model.num_params():,} params "
        f"(MLA latent={cfg.mla_latent_dim}, {cfg.n_experts} experts, "
        f"MTP={cfg.mtp_heads})")

    def batch(step: int):
        rng = np.random.default_rng(SEED * 1_000_003 + step)
        rows = []
        for _ in range(B):
            off = int(rng.integers(0, max(1, len(shard) - T - 1)))
            seg = np.asarray(shard[off: off + T + 1], dtype=np.int64)
            if len(seg) < T + 1:
                seg = np.concatenate([seg, np.full(T + 1 - len(seg), 1)])
            rows.append(seg)
        x = torch.tensor(np.stack(rows))          # (B, T+1)
        # TROC1 convention (spikes/tests): targets == input_ids, shift inside
        return x[:, :-1].contiguous()

    # ---- 3. train -------------------------------------------------------- #
    log(f"[train] {STEPS} steps · B={B} T={T} · AdamW 1e-3 · WSD-free smoke")
    loss_history: list[tuple[int, float]] = []
    model.train()
    tok0 = time.time()
    for step in range(1, STEPS + 1):
        x = batch(step)
        out = model(x, targets=x)
        loss = out["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = float(loss.detach())
        loss_history.append((step, lv))
        if step == 1 or step % 50 == 0 or step == STEPS:
            dt = time.time() - tok0
            tok_s = step * B * T / max(dt, 1e-9)
            log(f"  step {step:4d}  loss {lv:.4f}  "
                f"(z={float(out['z_loss'].detach()):.3f} "
                f"mtp={float(out['mtp_loss'].detach()):.3f})  "
                f"{tok_s:.0f} tok/s")
    first_loss, final_loss = loss_history[0][1], loss_history[-1][1]
    log(f"[train] loss {first_loss:.4f} → {final_loss:.4f} "
        f"({100 * (1 - final_loss / first_loss):.1f}% drop)")

    # ---- 4. atomic checkpoint + resume proof ----------------------------- #
    meta = CheckpointMeta(step=STEPS, tokens_seen=STEPS * B * T,
                          config_hash=cfg.compute_hash(), git_sha="local",
                          backend="cpu", loss=final_loss)
    save_checkpoint(CKPT / f"ckpt-{STEPS:07d}", meta, state={
        "model": model.state_dict(), "opt": opt.state_dict(),
        "config": cfg.to_dict(),
    })
    got = recover(CKPT)
    assert got is not None, "checkpoint did not commit"
    ck_dir, ck_meta = got
    state = load_state(ck_dir)
    model2 = TROC1(cfg)
    model2.load_state_dict(state["model"])
    # compare in eval mode on both sides: train-mode loss also folds the
    # z-loss and MTP aux terms, eval loss is pure CE
    model.eval(), model2.eval()
    fixed = batch(999)                           # held-out step id
    with torch.no_grad():
        live_loss = float(model(fixed, targets=fixed)["loss"])
        resumed_loss = float(model2(fixed, targets=fixed)["loss"])
    match = abs(resumed_loss - live_loss) < 1e-5
    log(f"[resume] {ck_meta.step} @ {ck_meta.backend} · live CE {live_loss:.6f} "
        f"· reloaded CE {resumed_loss:.6f} · match: {match}")
    assert match, "resume produced different weights"

    # ---- 5. generate (KV cache) ----------------------------------------- #
    prompt_text = "The model is a"
    prompt = torch.tensor(
        [[i + RESERVED for i in sp.encode(prompt_text)]], dtype=torch.long
    )
    t0 = time.time()
    out = model2.generate(prompt, max_new_tokens=40, temperature=0.0)
    gen_ms = (time.time() - t0) * 1000
    n_new = out.shape[1] - prompt.shape[1]
    decoded = sp.decode([int(i) - RESERVED for i in out[0].tolist()
                         if int(i) >= RESERVED])
    log(f"[generate] {n_new} tokens in {gen_ms:.0f} ms "
        f"({n_new / (gen_ms / 1000):.1f} tok/s, greedy, KV cache)")
    log(f"  prompt : {prompt_text!r}")
    log(f"  output : {decoded!r}")
    log(f"[done] total wall {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
