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
- [ ] **User:** add `KAGGLE_USERNAME` + `KAGGLE_KEY` (docs/SECRETS.md)
- [ ] **User:** run *Secrets Liveness* workflow → green
- [ ] **User:** run *Kaggle Smoke* workflow → green
- [x] Spike dispatch workflow (Actions pushes→runs→fetches spike kernels on Kaggle)
- [ ] Hot-swap spike on a stand-in base (llama.cpp alias swap) — needs Kaggle
      or local machine with internet
- [ ] Backend spike results (T4 vs TPU) + optimizer A/B results → recorded here

## Phase 1 — Data
[x] Data pipeline core + tests (source registry w/ blocklist, Gutenberg
    strip/normalize/quality, MinHash dedup, fertility gate, sha256 manifest)
[ ] Fetch jobs (Actions, network-enabled) pulling registry sources
[ ] Corpus v1 (≥500M clean tokens), license manifest, fertility gate,
    yield gate, per-language report → versioned Kaggle Dataset

## Phase 2 — Dense baseline (TROC-S)
[ ] Train end-to-end with resume kill-test green; eval suite live;
    teacher loop running per cycle

## Phase 3 — Scale + long context
[ ] 100M scale-up, ctx curriculum 8k→32k, needle@32k > 90%

## Phase 4 — MoE onion
[ ] Dense→MoE conversion checkpoint, language ring added post-freeze,
    T0/T1 cartridge registry format + SFT stage data

## Phase 5 — 1M hybrid
[ ] Sparse landmarks + retrieval ring + chunked prefill; needle@1M;
    3 GB RAM profile passes

## Phase 6 — Serve
[ ] QAT int4, GGUF/ONNX export, hot-swap verified, ≥10 tok/s device profile

## Phase 7 — Teacher v2 + modules
[ ] LLM-as-judge evals, T1 factory (one module per quota slice),
    bundles + interference cards, optional GRPO
