# Evaluation suite — plan (Phase 1 fills in harness)

Every metric below is tracked per cycle by the teacher; regressions block the
next gate (ARCH §6, §13-F2).

## Pretrain/quality
| Metric | Slice | Gate |
|---|---|---|
| Held-out loss / perplexity | per language (en, ne, hi, …) | canary ±5% |
| Canary loss curve | fixed step checkpoints | stored in evals/canary/ |
| Tokenizer fertility (chars/token) | per script (Devanagari!) | **before vocab freeze** |

## Long context (onion rings)
| Metric | Depths | Gate |
|---|---|---|
| Needle-in-haystack | 4k / 32k / 128k / 300k / 1M | >90% at trained depth |
| ppl-vs-length curve | log-spaced | no cliff after staged extension |
| Chunk-boundary recall | stride-64 summaries | ring B verified |

## Knowledge / reasoning
| Metric | Source | Gate |
|---|---|---|
| Book-QA (teacher-generated, held-out books, source-partitioned) | evals/qa/ | per-cycle track |
| Citation fidelity | ring C answers | quote matches source chunk |
| Abstention calibration | unsupported questions | "I don't know" rate up |
| PRM-lite / best-of-N (Phase 7) | verifiable problems | vs base |

## System (Phase 6)
| Metric | Profile | Gate |
|---|---|---|
| tok/s decode | 2–3 GB device, int4 | ≥10 tok/s |
| RAM ceiling | 3 GB / 8 GB profiles | fits with headroom |
| TTFT with prefix cache | warm/cold | measured, tracked |
| Spec-decode acceptance | MTP draft | auto-rollback if < threshold |

## Anti-leakage
- All eval items carry `source_id`; anything sharing a source with training
  data is **discarded** (minhash dedup runs before the split).
- Canary strings planted in eval only.
