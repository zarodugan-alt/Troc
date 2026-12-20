# Troc

**TROC-1** — a from-scratch, multilingual, knowledge-focused MoE text-model
family trained on open book sources, orchestrated by **GitHub Actions ↔
Kaggle** free compute (dual-T4 GPU sessions across weekly quota resets), taught by an AI
teacher-in-the-loop, and served as **swappable skill modules** on 2–8 GB RAM
devices with **up to 1M effective context**.

> Status: **Phase 2 — TROC-S training is active.** Training is GPU-only on
> dual T4s; the first dual-GPU/checkpoint-resume run is queued behind a
> pre-change session, so verify its annotations before calling the fix proven.
> Full design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) ·
> Progress: [`docs/ROADMAP.md`](docs/ROADMAP.md) ·
> Secrets: [`docs/SECRETS.md`](docs/SECRETS.md)

## How the loop works

```
you: "run"  →  teacher reviews/updates curriculum (PR)  →  Actions pushes
kernel to Kaggle  →  train on both T4 GPUs (wait for weekly reset as needed)  →  checkpoints
+ metrics heartbeats to a Kaggle Dataset  →  evals  →  teacher verdict  →  repeat
```

## Layout

| Path | Purpose |
|---|---|
| `docs/` | Architecture, secrets, roadmap (source of truth) |
| `troc/` | Python core: config, module contract, checkpoints, reference model |
| `kernels/train/` | Kaggle training script-kernel (resume + heartbeat + refusal parsing) |
| `kernels/spike/` | Phase-0 spikes: backend (dual-T4/CPU) and optimizer A/B |
| `modules/` | Cartridge contract (empty until Base v1.0) |
| `curriculum/` | Teacher lesson plans (teaching lives as artifacts) |
| `teacher/` | Teacher prompt pack + verdict schema |
| `evals/` | Evaluation suite plan |
| `scripts/` | Secret check, Kaggle push, YAML validation |
| `.github/workflows/` | CI, secrets liveness, Kaggle smoke test |

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q            # unit tests (torch tests auto-skip if absent)
python scripts/validate_yaml.py
```

## Getting the pipeline live

1. Add `KAGGLE_USERNAME` + `KAGGLE_KEY` — see [`docs/SECRETS.md`](docs/SECRETS.md).
2. Actions → **Secrets Liveness** → Run workflow (must go green).
3. Actions → **Kaggle Smoke** → Run workflow (verifies API connectivity).
4. Then Phase 1 begins: data pipeline → corpus v1 → first training run.
