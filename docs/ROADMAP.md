# Roadmap — Phase status

Legend: [x] done · [~] in progress · [ ] not started

## Phase 0 — Skeleton (current)

- [x] Consolidated spec: `docs/ARCHITECTURE.md`
- [x] Secrets guide: `docs/SECRETS.md` + liveness workflow
- [x] Repo skeleton (`troc/`, `kernels/`, `curriculum/`, `teacher/`,
      `modules/`, `evals/`, `scripts/`)
- [x] Config schema with reserved vocab, adapter manifest, router
      conditioning interface (unit-tested)
- [x] Module contract (`modules/module.schema.yaml` + validator, unit-tested)
- [x] Atomic checkpoint + resume probe (unit-tested; kill-test CI harness)
- [x] Reference tiny model (dense + MoE + conditioning hooks; torch tests
      auto-skip when torch absent)
- [x] Kaggle train-kernel skeleton (heartbeat, refusal parsing, resume)
- [x] Backend spike + optimizer spike kernels (run on Kaggle)
- [x] **User:** add `KAGGLE_USERNAME` + `KAGGLE_KEY` (docs/SECRETS.md)
- [x] **User:** run *Secrets Liveness* workflow → green (run 49594010100)
- [x] Spike dispatch workflow (Actions pushes→runs→fetches spike kernels on Kaggle)
- [x] *Kaggle Smoke* workflow → green (run 49697326673 — API reachable with stored creds)
- [ ] Hot-swap spike on a stand-in base (llama.cpp alias swap) — needs Kaggle
      or local machine with internet
- [x] Backend spike results + optimizer A/B results → recorded below (TPU run pending)

### Step-0 spike results (Kaggle, 2× Tesla T4, bf16 ✓, torch 2.11+cu130)

Backend spike — MoE tiny (d256, 6L, 8 experts top-2), B=8 × T=512 × 10 steps:

| metric | value |
|---|---|
| throughput | **15,698 tokens/s** (2.61 s for 40,960 tokens) |
| final loss | 5.1213 (identical to local CPU run → device determinism ✓) |

Optimizer spike — dense (d256, 6L, d_ff512), 40 steps each:

| optimizer | seconds | final loss | peak VRAM |
|---|---|---|---|
| **AdamW** | **1.67** | 1.0457 | 488.6 MB |
| Adafactor | 1.82 | 0.1119 | 457.8 MB |
| Muon | 2.34 | 1.0252 | 473.2 MB |

**Stack decisions (ARCH §6/§13):**
- **Default optimizer: AdamW** for TROC-S dense baseline (fastest at reference scale).
- **Adafactor = scale-up candidate**: same speed, less state (O(m+n) vs O(2mn)),
  and it wins the synthetic task — revisit at ≥1B where 2.2B×Adam ≈ 26 GB won't fit T4.
- **Muon deferred**: slowest here (Newton-Schulz overhead) + known MLA structural
  misalignment in the 2026 literature; re-evaluate only on block-aligned stacks.
- Backend: T4 path proven end-to-end (push→run→metrics). TPU session run still pending.

## Phase 1 — Data
- [x] Data pipeline core + tests (source registry w/ blocklist, Gutenberg
    strip/normalize/quality, MinHash dedup, fertility gate, sha256 manifest)
- [x] Fetch jobs (Actions, network-enabled) — `data-fetch.yml` (self-triggers
    on data-pipeline changes)
- [~] Corpus v1 → versioned Kaggle Dataset `troc-corpus-v1`
    — **v1: 223,109,960 tokens / 2,484 docs, fertility gate PASSED**;
    **v1.1 building**: + held-out `eval/` split (post-dedup, per-language,
    hash-stable — `troc/data/split.py`), tokenizer/fertility now train-only
    (grow toward ≥500M with larger fetches)
    (clean→dedup→split→SentencePiece→fertility→packed uint16 shards +
    license manifest with per-doc `split` field; publish step in data-fetch.yml)

## Phase 2 — Dense baseline (TROC-S)
- [~] Trainer built (`kernels/train/train.py`): TROC-S 264.8M, AdamW+WSD,
    bf16 autocast, deterministic resume, heartbeat, metrics-as-annotation;
    local kill/resume verified. First Kaggle run gated on corpus v1.
- [x] Trainer label-shift fix: model contract = aligned targets (HF-style
    internal shift); pool.batch's pre-shifted y double-shifted labels
    (was training p(x[i+2]|x[0..i])) — fixed in 5b4e544
- [x] run_train v2: watches live sessions instead of pushing (no killed
    sessions), wall-clock timeouts on every kaggle call, progress+errors as
    one compact annotation, poll-timeout exits 0 with resume hint
- [~] Eval suite harness built: `evals/ppl.py` (per-language held-out ppl),
    `evals/needle.py` (perplexity needle, recall-rate gate >90%) + tests —
    in-trainer EVAL_PPL_JSON wired (layout-tolerant eval/ manifest lookup);
    first numbers next session
- [~] **First full training run COMPLETE** (run 49854655313, v7, fixed
    labels): **2000/2000 steps · 8,192,000 tokens · 617.3 tok/s ·
    wall 13,271s (3.69h) · final loss 5.370** (tail oscillates 4.9–6.1;
    WSD decay active 1800→2000) · 2×T4 bf16 · batch 2 × seq 2048
    — auto-continuation added: `TROC_STEPS_PER_SESSION=6500` (≈12h/session
    at current speed) extends the plan on every resume
- [ ] Train end-to-end with resume kill-test green; eval suite live;
    teacher loop running per cycle

## Phase 3 — Scale + long context
- [ ] 100M scale-up, ctx curriculum 8k→32k, needle@32k > 90%

## Phase 4 — MoE onion
- [ ] Dense→MoE conversion checkpoint, language ring added post-freeze,
    T0/T1 cartridge registry format + SFT stage data

## Phase 5 — 1M hybrid
- [ ] Sparse landmarks + retrieval ring + chunked prefill; needle@1M;
    3 GB RAM profile passes

## Phase 6 — Serve
- [ ] QAT int4, GGUF/ONNX export, hot-swap verified, ≥10 tok/s device profile

## Phase 7 — Teacher v2 + modules
- [ ] LLM-as-judge evals, T1 factory (one module per quota slice),
    bundles + interference cards, optional GRPO
