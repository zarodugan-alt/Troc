# TROC-1 — Consolidated Architecture

> Single source of truth. Every design decision below was made in the design
> review (2026-12-15) and is binding until changed by a versioned PR.
>
> Status legend: ✅ decided · 🔧 Phase 0 skeleton exists · ⏳ future phase

---

## 0. Vision

A from-scratch, multilingual, knowledge-focused text model family trained on
open book sources, orchestrated by **GitHub Actions ↔ Kaggle** free compute,
taught by an AI teacher-in-the-loop, served as **swappable skill modules** on
devices with **2–8 GB RAM**, with an **effective context up to 1M tokens**.

Design principles:

1. **Physics honesty** — never claim dense-1M on 3 GB; layered context instead.
2. **Fragmented-quota native** — every stage resumable; the weekly quota
   cadence (GPU → TPU → reset) *is* the development cadence.
3. **Build the base first, module-ready from day 1** — no redesign later.
4. **Teacher-gated changes** — recipes change only via reviewed, versioned
   config PRs with canary runs.

---

## 1. Verified constraints (Dec 2026)

| Constraint | Value |
|---|---|
| Kaggle GPU quota | ~30 h/week (2× Tesla T4 16 GB, 29 GB RAM, max 12 h/session) |
| Kaggle TPU quota | ~20 h/week (TPU v5e-8 since 2026 — v3-8 retired; CLI `--accelerator TpuV5E8`, 16 GB HBM/chip, max 9 h/session) |
| Quota reporting | `kaggle quota` (CLI) reports exact used/remaining/total hours per accelerator — run_train.sh preflights before push; refusal parsing kept as fallback |
| Actions limits | 6 h/job → async push + poll pattern, `concurrency` guard |
| Kaggle disk | 20 GB `/kaggle/working` → state lives in versioned Kaggle *Datasets* |
| T4 hardware traps | Turing sm75: **no bf16, no FlashAttention-2** → fp16+GradScaler, xformers/SDPA |
| Target inference | 2–3 GB RAM device: "very high" context (≥128k effective); 7–8 GB: full 1M effective |
| Weekly compute | ≈1–2×10¹⁹ effective FLOPs (GPU+TPU combined) |

### Compute budget → model tiers ✅

| Tier | Config | Train cost | Role |
|---|---|---|---|
| TROC-S | 150–300M dense | ~1 week | Proof of the whole loop, spike platform |
| **TROC-M** ⭐ | **~2–3B total MoE / ~400–550M active**, 10–14B tokens | **~3–6 weeks** | Flagship |
| TROC-L | 5–8B total / 700M–1B active | +6–12 weeks | Stretch, later |

MoE is the lever: total params (knowledge) decouple from active params
(speed). Train at 500M cost, store ~2–3B of knowledge.

---

## 2. System map

```
[A data factory] → [B training rig on Kaggle] ←→ [D orchestrator: GitHub Actions]
                                                  ↕
                                          [E teacher loop (me + optional API)]
                                                  ↓
                          [C TROC-1 onion-MoE architecture] → [F serving: onion rings,
                                                                module cartridges, int4]
```

---

## 3. TROC-1 backbone spec ✅ (reference config for TROC-M; tuned by spike)

```
Layers        : 32, pattern = 5 local sliding-window(4096) : 1 global(full) — Gemma-style
d_model       : 1024–1536, heads 16–24 × 64, GQA kv=4
Norms         : RMSNorm (pre), QK-Norm on, logit soft-cap on
FFN           : SwiGLU, gated zero-init residuals
Positions     : RoPE (partial 25–50% dims) + YaRN staged extension; iRoPE as ablation
Global layers : MLA-lite latent KV + chunk-summary sparse attention,
                1 shared indexer per 4 global layers (IndexShare-style idea)
MoE FFN       : 32–64 fine-grained experts (d_ff 512) + 1 shared expert (d_ff 1536–2048),
                top-2/4, fp32 router, aux-loss-free per-expert bias + router z-loss,
                expert groups = onion rings (general / language / domain)
MTP           : 1–2 lightweight next-k heads → training signal + native draft model
Precision     : T4 = fp16+GradScaler+fp32 master; TPU = bf16; fp32 sensitive ops
Envelope      : ~1.9–3B total / ~400–550M active → int4 ≈ 1.0–1.1 GB
```

Worked math (d=1024, L=32): attn ≈84M + shared ≈150–200M + routed ≈1.6B
→ ~1.85–2B total; active ≈330–450M (+embeddings/MTP ≈ 2.0–2.2B).

### Dense-first MoE staging ✅
Phase 2 trains dense; MoE conversion happens at a checkpoint (FFN→experts,
router warm-start). Router conditioning interface exists from day 1.

---

## 4. The Context Onion (RAM-adaptive) ✅

| Device RAM | Weights (int4) | Ring A dense | Ring B sparse/MLA landmarks | Ring C retrieval + n-gram | Effective ctx |
|---|---|---|---|---|---|
| 2–3 GB | ≤1.5 GB | 8–16k | to 128–256k | yes | **"very high"** |
| 4–6 GB | ≤2 GB | 16k | to ~512k | yes | ~512k |
| 7–8 GB | ≤2.5 GB | 16–32k | full 1M (stride-64 summaries) | yes | **full 1M** |

- KV math: MLA-lite ≈576 B/token/layer → int4 ≈288 B: dense 16k×32 layers
  ≈150 MB; 1M as stride-64 summaries on global layers only ≈25 MB; retrieval
  index for a 1M-token book ≈6 MB. **Context machinery <0.2 GB total.**
- Prefill, not RAM, is the 1M bottleneck on weak CPUs (10¹⁵ FLOPs) →
  **lazy/progressive loading**: inner ring streams first (answer immediately),
  outer rings load on demand. 1M = *reachable*, not always resident.
- Chunked prefill (1–4k chunks → paged int4 KV) at ingest, training, serving.
- RAM profile auto-config: runtime measures free RAM → picks ring sizes,
  quant level, expert-cache tier.

---

## 5. 2026 frontier feature matrix (all adopted or scheduled) ✅

| Feature | Source | Adoption |
|---|---|---|
| Fine-grained experts + shared expert | DeepSeekMoE/V3 | Core MoE ✅ |
| Aux-loss-free / quantile balancing | DeepSeek-V3, Kimi K3 | Router bias trick ✅ |
| MLA latent KV | DeepSeek-V2 | Global layers (RAM enabler) ⏳ |
| Sparse attention (DSA/NSA/MSA) | DeepSeek-V4, MiniMax | Landmark/chunk summaries ⏳ |
| IndexShare (1 indexer/4 layers) | GLM-5.2 | Same idea on global layers ⏳ |
| CSA+HCA chunk compression | DeepSeek-V4 | Outer-ring chunk summaries ⏳ |
| 5:1 local:global interleave | Gemma 3/4 | Default layer pattern ✅ |
| iRoPE (RoPE/NoPE) | Llama 4 | Ablation ⏳ |
| DeltaNet/lightning/linear hybrids | MiniMax, Qwen3.5, Kimi K3 | Phase-5 ablation ⏳ |
| MTP multi-token prediction | DeepSeek-V3 | Train signal + spec decode ⏳ |
| Native INT4 QAT | Kimi K2.6 | Train quantized-ready ⏳ |
| Layer-wise precision (late layers high-prec) | Nemotron NVFP4 | QAT plan ⏳ |
| Muon/MuonClip optimizer | Kimi | Spike-tested vs AdamW/Adafactor 🔧 |
| Mid-training data-mix stage | DeepSeek, Baidu | Stage 3 ⏳ |
| Distillation from big teacher | R1, Llama 4 | Teacher-generated SFT/CoT ⏳ |
| GRPO/RL + thinking modes | R1, everywhere | DPO first, GRPO later ⏳ |
| Prefix/radix caching, paged KV, chunked prefill | vLLM | Serving core ⏳ |
| External memory / n-gram recall | DeepSeek V4.1, Qwen4 | Ring C + n-gram layer ⏳ |
| Tool use, grammar-constrained output | Frontier consensus | SFT stage ⏳ |

---

## 6. Training pipeline (gated; teacher approves each gate) ⏳

```
0. Proof            : TROC-S end-to-end + backend/optimizer/hot-swap spikes   🔧
1. Base pretrain    : TROC-M MoE, 10–14B curated tokens, length+quality curriculum
2. Long-ctx phase   : 8k→32k→128k→(sparse)1M, YaRN + needle curriculum, ppl-vs-length gates
3. Mid-training     : knowledge/long-doc heavy mix
4. SFT              : teacher book-QA + CoT distillation + tools/grammar + T0 cartridges
5. DPO              : preference polish (GRPO later)
6. QAT int4 + export: GGUF/llama.cpp + ONNX, device benchmarks (2–3GB & 7–8GB profiles)
7. Upgrade rings    : T2 expert-packs, L-tier, SSM ablation, RL
```

### Schedules & optimizers ✅
- **WSD (Warmup-Stable-Decay)** — any-point resumable; correct schedule for
  quota-fragmented training. Warmup must complete inside session 1.
- Token-based batching ≥0.5–1M tokens/step; grad clip 1.0.
- Optimizer chosen by Phase-0 spike (AdamW vs Muon vs Adafactor).
  ⚠️ Documented 2026 failure: Muon orthogonalization misaligned with MLA
  blocks — small-scale A/B mandatory before scale-up.

---

## 7. Data pipeline ✅

Sources (license-safe only): Project Gutenberg (+multilingual), Standard
Ebooks, Wikibooks, OpenStax/LibreTexts/CK-12 (CC), UN/WHO/FAO docs
(multilingual), Wikipedia/Wiktionary (knowledge supplement).
**Blocked:** Books3, LibGen.

Pipeline: fetch → strip boilerplate → **license manifest per shard** →
minhash dedup (**before** train/eval split) → fastText language ID → quality
score → **SentencePiece multilingual tokenizer** → packed fixed-length
sequences → versioned Kaggle Dataset.

Gates:
- **Fertility gate (pre-vocab-freeze):** chars/token per language under
  threshold — the one data mistake that cannot be fixed after v1.0.
- **Yield gate:** measured dedup yield vs projection; synthetic teacher
  buffer + tagged multi-epoch sampling (WSD-stable tolerates repeats).
- Corpus v1 target: 0.5–2B clean tokens → 10–14B for flagship with mixing.

---

## 8. Orchestration: GitHub Actions ↔ Kaggle 🔧

Secrets (see `docs/SECRETS.md`): `KAGGLE_USERNAME`, `KAGGLE_KEY`,
optional `TEACHER_API_KEY`.

```
cron/manual trigger
 ├─ 1. data job      : fetch/clean/shard → kaggle datasets create (versioned)
 ├─ 2. train job     : kaggle kernels push + async run (data attached; setup-only internet)
 │      └─ 12h death is EXPECTED → checkpoint → Dataset push → resume-with-offset
 │      └─ refusal parsed → flip pool: GPU → TPU → WAITING_RESET
 ├─ 3. eval job      : per-lang ppl, QA-from-books, needle 32k→1M, device bench
 ├─ 4. teacher job   : metrics+history+quota → verdict + config PR + issue
 └─ 5. gate          : approve config PR → next directive
```

State machine states: `IDLE → RUNNING_GPU → RUNNING_TPU → WAITING_RESET → IDLE`
(+ `FAILED` with alarm). Quota refusal detection = parse Kaggle error strings.

Safety: `concurrency` group prevents double-runs; metric heartbeat every
10 min to Dataset; atomic checkpoints (tmp→rename); CI kill-test
(train→SIGKILL→resume→loss-continuity assert).

---

## 9. Teacher loop ✅ (semi-auto now → hybrid later)

- **Between runs:** I review metrics/evals, rewrite curriculum/config as
  versioned PRs, trigger on your "run" (or cron while quota remains).
- **Lesson plans** accumulate in `curriculum/` — teaching lives as artifacts.
- **Later:** `TEACHER_API_KEY` enables a first-pass background teacher with
  guardrails (schema-validated configs, S-tier canary before any scale-up,
  spend caps, your approval for major changes, rollback = revert PR).
- Prompts/rubrics: `teacher/PROMPTS.md`.

---

## 10. Module system (built AFTER base v1.0; architecture ready now) ✅

**Ten module-readiness constraints (binding from Phase 0):**

1. Reserved vocab from day 1: `<|mod:00–63|>`, `<|lang:*|>` (256),
   `<|think|> <|crit|> <|cite|> <|retrieve|> <|tool|>` — **vocab frozen at
   Base v1.0**; adding tokens later = embedding resize = forbidden.
2. Adapter hook points frozen: `attn.{q,k,v,o}` + `ffn.{gate,up,down}`,
   declared in `adapter_manifest`; export must never fuse them away.
3. Router conditioning `logits += W_cond @ c`, **c=0 by default** — T2
   expert-packs plug in later with zero architecture change; unit-tested day 1.
4. Untied `lm_head`, standard RMSNorm — no exotic fusions.
5. Versioned config: `arch_version`, `adapter_api` in every checkpoint.
6. **Base freeze protocol:** Base v1.0 = weights-hash freeze; modules bind to
   `base@v1.0`; base v2.0 triggers teacher-run rebase/retention check.
7. Stable expert-group IDs (0=general, 1=language, 2=domain) in config.
8. Export preserves LoRA-able linears (hot-swap spike proves it on stand-in).
9. `modules/` contract exists from Phase 0 — adding skills is data, not surgery.
10. T0 prompt-cartridges are pure config (usable the day base ships).

**Cartridge tiers:**

| Tier | What | Size | Swap | Ships |
|---|---|---|---|---|
| T0 prompt | skill prompts/examples/tools | KB | instant | Phase 4 |
| T1 adapter ⭐ | LoRA r=8–64 | 20–150 MB | ms (mmap hot-swap) | Phase 4–6 |
| T2 expert-pack | gated onion expert group | 100s MB | ~1 s | Phase 7 |
| T3 specialist | task-vector/cascade | GB | slow | only if needed |

Factory = your quota loop: **one module per quota slice** (a LoRA trains in
one Kaggle session). Registry: `modules/` + eval cards (skill gain +
**cross-module interference**); bundles capped at 2–3 modules; signed
checksums; no arbitrary URL loading.

RAM with modules (3 GB device): base int4 ~1.1 GB + rings ~0.2 GB +
1–2 adapters ~0.1–0.3 GB + headroom → ~1.9–2.1 GB ✓.

Proven stack (vLLM/SGLang/LoRAX multi-LoRA, S-LoRA, llama.cpp hot-swap via
model aliases, mergekit TIES/DARE) — we build the system, not the primitives.

---

## 11. Serving & speed ✅ (details: §13 issue register, Phase 6)

- Runtimes: **GGUF/llama.cpp** (CPU devices, hot-swap aliases), ONNX (mobile).
- int4 weights (QAT, not just post-hoc), int4/MLA KV pages, GQA.
- TTFT: prefix/radix cache, lazy onion load, KV eviction (H2O/SnapKV),
  token merging, semantic cache.
- Decode: **LayerSkip self-spec** (LayerDrop training dual-use), MTP+tree
  verify (EAGLE-style), lookahead/Jacobi, adaptive top-k routing,
  expert-popularity pinning, S→M cascade, NPU offload for embeddings.
- Targets: ≥10 tok/s on 2–3 GB class devices (measured, per device profile);
  spec-decode acceptance monitored with auto-rollback.

## 12. Reasoning plan ✅

1. Synthetic textbook engine (teacher, exercise→solution) — highest leverage.
2. Trace distillation (English CoT → translate to target languages;
   thinking-language control token).
3. Adaptive think budget (difficulty router → fast-easy / slow-hard).
4. PRM-lite + best-of-N / self-consistency.
5. Self-refine trained formats.
6. Tools (calculator, book-search, grammar constraints).
7. DPO → GRPO with verifiable rewards (quota-feasible at 500M-active).
8. Error-driven curriculum: teacher mines our failures → targeted data.

---

## 13. Training issues register (condensed; full detail in PRs as guards) ✅

| Area | Key risks | Standing guards |
|---|---|---|
| Stability | loss spikes, fp16 overflow, wrong LR | WSD+rewind, GradScaler, skip-step, canary baseline loss curve, S-tier LR sweep |
| Optimizer | Muon×structure mismatch | Phase-0 A/B spike; per-block optimizer config |
| MoE | router collapse, drop, from-scratch instability | aux-free bias+z-loss, load dashboard, dense-first conversion, conditioning unit test |
| Data | contamination, yield shortfall, fertility, packing bugs, corruption | dedup-before-split, held-out authors, canaries, fertility gate, golden packed-vs-unpacked test, sha256 manifests |
| Infra | session death, quota refusal, TPU recompiles, 16 GB optimizer OOM, no-internet pip, Actions 6 h, 20 GB disk | atomic ckpt+heartbeat+kill-test, backend-agnostic state, static shapes+parity test, Adafactor/8-bit+offload (TPU-first for big MoE), wheelhouse dataset, poll+concurrency, datasets-not-disk |
| Long-ctx | ppl cliff, sparse instability, OOM | staged YaRN extension with gates, anchor full-attn layers, context parallelism ≥32k |
| Loop | bad teacher recipe, irreproducibility | schema validation, mandatory S-tier canary, spend caps, config-hash+git-SHA artifacts |
| Post-train | SFT forgetting, DPO hacking, QAT drop | replay+KL+ppl gates, frozen ref+β tuning, late short QAT + late-layer precision |
| Modules | interference, base drift, unsafe loading | eval cards, freeze protocol, signed registry only |

**Day-1 safeguards in code:** resume kill-test · loss-spike rewind · shard
checksums · metric heartbeat · baseline canary · golden packing tests ·
cross-backend parity · versioned config+rollback · module-contract unit
tests · secret-liveness workflow.

---

## 14. Phases & exit criteria

| Phase | Deliverable | Exit criterion | Status |
|---|---|---|---|
| 0 Skeleton | repo, workflows, schemas, spikes, teacher pack | CI green; secret-liveness passes after secrets added | 🔧 in progress |
| 1 Data | corpus v1 + license manifest | ≥500M clean tokens + per-language report | ⏳ |
| 2 Dense baseline | TROC-S dense 4k ctx | eval suite live; teacher loop daily | ⏳ |
| 3 Scale + long ctx | 100M → ctx curriculum 32k | needle@32k >90% | ⏳ |
| 4 MoE onion | expert conversion + first language ring | ring swap without retraining core | ⏳ |
| 5 1M hybrid | sparse + retrieval + chunked prefill | needle@1M + 3GB RAM profile passes | ⏳ |
| 6 Serve | int4 export, runtimes, benchmarks | ≥10 tok/s on target profile | ⏳ |
| 7 Teacher v2 + modules | LLM-as-judge, T1 cartridges factory | eval cards + hot-swap verified | ⏳ |

---

## 15. Honest limits

- Dense-1M on 3 GB is physically excluded (by design; layered instead).
- Flagship ≈ in-domain rival of much larger dense models on book/knowledge/
  multilingual evals; frontier math/agent needs the RL stage (Phase 7).
- Multimodal reserved as a future ring; tokenizer frozen at v1.0.
- Kaggle ToS: internal/personal use; quotas may change without notice.
