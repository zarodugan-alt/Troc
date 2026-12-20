# HANDOFF — building the TROC model (read first in a new session)

> Current continuation: Arena branch `arena/6e002e17-troc`, based on main
> merge `72f7401d0df863a5a81e7fb1f43a1ef369eec2c6`. GPU-only/dual-T4 and
> flat-checkpoint changes were merged via PR #12; 3000-step/quota changes via
> PR #13. Main run `50550657021` was still active on the pre-change trainer;
> updated T4x2 run `50564179742` was pending. TPU wait run `50552216600`
> completed without quota use and reported its Kaggle request remains QUEUED.
> The user now wants a TPU retry: this branch restores the TPU workflow as a
> manual + two-hour queue monitor, preserves the existing queued request (no
> delete/re-push), and injects Actions trainer config into the actual kernel
> bundle. Validate `world=2`, `data_parallel=True`, and resume step in GPU;
> TPU success requires actual allocation and a short XLA canary first.
>
> The detailed historical operating notes below were inherited from prior
> sessions; rely on the current status above where they conflict.
>
> Session `arena/cdbe6770-troc` · detailed operating notes originally updated
> 2026-12-19 03:0x UTC. This file is the single source of continuity: mission,
> live state, all tricks/gotchas learned the hard way, and the ranked next steps.

### Live follow-up (checked 2026-12-19 ~04:05 UTC)

- Data Fetch run `50435814272` completed successfully.
- TROC-S run `50435504441` (job `155619023576`) and TPU run `50435504400`
  were still in progress. On `main`, TROC-S `50435814275` and TPU
  `50435814265` were pending behind the serialized session group.
- Started a background continuous watcher: `scripts/watch_training_runs.py`
  via the process `TROC training monitor`; it discovers new TROC-S/TPU runs
  every five minutes and prints result annotations on completion.
- Completed main-branch GPU runs provide new evidence: `50435814275` and
  `50531485995` both succeeded but still showed empty restore inventories and
  `[steps: 0,2000]`. The latter reported 8.192M tokens, 699 tok/s, final loss
  4.726 (down from ~5.36, but still a fresh independent run), and working
  `GEN_JSON`. Edge export failed; its surfaced error was truncated by the log
  annotation path. The trainer now emits concise `GEN_FAILED`/`EDGE_FAILED`
  causes plus one-line traceback diagnostics for future runs.
- TPU `50532389542` completed its 120-minute queue grace successfully as a
  wait-only run; TPU quota remained untouched. Latest observed sessions
  `50550657021` (GPU) and `50552216600` (TPU) were still in progress.
  Continuous monitor is running at five-minute cadence, skips historical
  annotation downloads, and watches current/new run transitions.
- **GPU-only direction:** per user request, TPU is retired. The TPU workflow
  file has been removed on this branch and the watcher now tracks only TROC-S.
  Existing TPU run `50552216600` could not be cancelled through the available
  Actions integration (API 403); its current queue-wait job may finish its
  grace period, but no further TPU dispatch should be started.
- **Dual-T4 execution:** trainer now enables `torch.nn.DataParallel` across all
  visible CUDA devices when the configured batch can feed each device. A
  loss-only wrapper avoids gathering full vocabulary logits to GPU 0 during
  training; eval, generation, export, and checkpoint state remain on the
  unwrapped base model. Metrics count the actual global batch, not replicas.
- **Resume fix now implemented on this branch (not yet deployed to main):**
  `troc/checkpoint.py` publishes a step-stamped root-level hardlink/copy pair
  after each committed checkpoint; startup materializes those flat Kaggle
  outputs back into the standard checkpoint directory before `recover()`.
  Added a round-trip test simulating the nested-output loss. This directly
  addresses the confirmed empty nested restore path while preserving the
  existing meta-last checkpoint commit protocol. Next verify it in a Kaggle
  run: nonzero `[resume] step ...` and `steps:[old,new]` are the acceptance
  criteria. Do not assume fixed until that annotation arrives.

## 1. Mission & where we are (~10% overall)

User's standing instruction: *"use any means needed … just give me the results
I want"* — autonomously build **the model described in `docs/ARCHITECTURE.md`**
(the flagship **TROC-M**, §3) and keep training running without asking questions.

| Layer | State | % |
|---|---|---|
| Engineering (arch code, trainer, tests, CI, resume, generation, export, automation) | done — 94 tests (72 without torch), CI green | ~100% |
| **TROC-S** (~265M dense, first tier, currently training) | only **one** real 2,000-step session has ever completed (8.19M tok, loss ≈5.36). Resume across sessions was broken until 2026-12-18 and the pull-test result is still unknown (see §6) | ~10–15% trained |
| **TROC-M** flagship (2–3B total / 400–550M active MoE, 10–14B tok) | not started (Phase 4, converted from a finished dense checkpoint) | 0% |
| Phone deliverable (ONNX fp32+int8 export) | built; runs at every session end (`EDGE_JSON`) | done (needs trained weights) |

## 2. Model specs (verbatim essentials)

- **ARCH §3 line 67 — TROC-1 backbone = reference config for TROC-M:** 32 L,
  5 local sliding-window(4096):1 global; d_model 1024–1536, heads 16–24×64,
  GQA kv=4; RMSNorm pre, QK-Norm, logit soft-cap; SwiGLU zero-init residuals;
  RoPE partial 25–50% + YaRN; global layers = MLA-lite latent KV +
  chunk-summary (chunk=64 summaries, indexer_every=4), 1 shared indexer per 4
  global layers; MoE FFN 32–64 fine-grained experts (d_ff 512) + 1 shared
  expert (d_ff 1536–2048), top-2/4, fp32 router, aux-loss-free bias + router
  z-loss, expert groups = onion rings; MTP 1–2 heads; TPU=bf16, T4=fp16+GradScaler;
  **envelope ~1.9–3B total / ~400–550M active → int4 ≈ 1.0–1.1 GB.**
  Dense-first: Phase 2 trains dense, MoE conversion at checkpoint.
- **TROC-S (currently training):** `troc/model.py::troc_s_config` —
  d_model 1024, 18 L, 16 heads, 4 kv×64, d_ff 2730, window 1024,
  global_every 6 (globals 5/11/17), rope_fraction 0.5, vocab RESERVED+32000,
  cond_dim 64, softcap 20.0; ~265M params; sized for single T4, bf16.
- **Tiers (ARCH §1):** TROC-S 150–300M dense ~1 week · **TROC-M ⭐ flagship
  10–14B tok, 3–6 weeks** · TROC-L 5–8B +6–12 weeks.
- Measured: TROC-M reference 1,918,081,888 total / 406,033,248 active.

## 3. Repo map (branch `arena/cdbe6770-troc`, merged to `main`)

- `troc/backbone.py` (866 L) — AttnCache, `_score_cached`, YaRN `build_rope`,
  `TROC1`, `troc1_config`/`troc_m_config` (MoE/MLA/MTP flagship path).
- `troc/model.py` — TROCTiny + `troc_s_config` (line ~298) + YaRN/mscale superset.
- `troc/config.py` — `RESERVED=512`, EOS, TROC-1 fields, `derive_expert_groups`.
- `troc/export.py` — ONNX export (dynamo, logits-only, opset 18, external-data
  sidecar) + int8 quantization; rejects MoE configs.
- `troc/checkpoint.py` — atomic meta-last checkpoints; `recover()` = newest
  *committed* `ckpt-XXXXXXX/` dir under `WORK/checkpoints`.
- `kernels/train/train.py` (~850 L) — the trainer kernel:
  `detect_backend`, `ShardPool.batch(step, rank)`, `build_config/build_model`,
  `plan_total_steps(step0, max, per)` (fresh→[0,2000]; resume≥max→+per/session),
  `sample_text()` (GEN), `_restore_prior_output()` (§6), `_prune_ckpts(keep=2)`,
  session-end blocks: eval → GEN_JSON → metrics → heartbeat → EDGE_JSON.
- `scripts/bundle_spike.py` — flattens `troc/*` + entry into ONE
  `train_full.py` (Kaggle push uploads only `code_file`). CHUNKS =
  config, checkpoint, model, backbone, export.
- `scripts/run_train.sh` (GPU/T4) & `scripts/run_train_tpu.sh` (TPU) —
  quota preflight, bundle+**slug stamp**, push/watch/poll, annotation surfacing
  (metrics, GEN, EDGE, resume/restore lines), quota gates, hourly-cron exits.
- `.github/workflows/train.yml` / `train-tpu.yml` — push + workflow_dispatch +
  **hourly `schedule` cron** (fires only from default branch after merge),
  concurrency groups `troc-train-gpu` / `troc-train-tpu`
  (`cancel-in-progress: false`), `permissions: contents: write` (present but
  pushing still rejected — see §8), timeout-minutes 240 / 330.
- `tests/` — `test_pack.py` (94-test suite incl. sample_text/restore),
  `test_troc1.py`, `test_export_edge.py`. `scripts/validate_yaml.py` (9 YAMLs).
- `HANDOFF.md` — this file.

## 4. Training state (as of 2026-12-19 03:00 UTC)

- **Sessions (all TROC-S, T4, 2×T4? no — `cuda-x2` world=1):**
  v7 `49854655313` 2000/2000 · 617 tok/s · loss 5.370 — v8 `49904345982`
  fresh restart [0,2000] · 657 tok/s · 5.357 — v9 (old trainer) [0,2000]
  683 tok/s · 5.348 — v10 (new trainer) [0,2000] 664 tok/s · 5.366 —
  v11 [0,2000] (resume pull empty) — v12 `50293736254` [0,2000] 696.6 tok/s
  · **final_loss 5.368** · GEN_FAILED (the `_RES` bundle bug — FIXED in
  `9a223ac`, never yet observed working on Kaggle).
  Loss plateau ~5.36 is expected: every session restarted at step 0.
- **Quota:** GPU 30h/week resets **Sat 00:00 UTC** (2026-12-19T00:00Z —
  already reset; at 21:25 Dec-18 it showed 0.24h left → sessions stalled
  ~15:37 Dec-18 → 00:00). TPU 20h/week, **0.00h used**, same reset.
  Format from `kaggle quota`: `GPU <used>h <remaining>h <total>h <reset-ISO>`
  → awk fields $3=remaining, $5=reset.
- **Gates:** GPU needs ≥3.6h remaining to start a session (fresh session
  ≈3.4h at ~690 tok/s); TPU ≥2.0h. Below gate → notice + exit 0 (cron retries).
- **TPU:** kernel `troc1-tpu-001` has been **QUEUED since 2026-12-18 05:17 UTC**
  (fresh request created after deleting a stale one). The "wedged" queue was
  actually **capacity absence**: a brand-new request also sat 120 min with
  quota untouched. Wait-mode = steady state: each run waits one 120-min grace
  stage, exits clean, hourly cron re-attaches. Never delete a queued request
  unless it provably never ran (`TROC_SLOT_RESET`, now always '0').
- **Automation (current design, replaces the dead self-push chain):**
  hourly cron (`7 * * * *` GPU, `23 * * * *` TPU, default branch only) →
  each run does ONE unit of work: watch live session (budget 225 min) /
  push session if kernel COMPLETE + quota ≥ gate / notice quota-or-queue wait
  → exit. Session end → harvest annotations → next cron (≤1h idle) pushes the
  next session. **No run ever pushes git commits anymore.**

## 5. How monitoring works

- Annotations are the ONLY channel (job logs are sandbox-blocked:
  `results-receiver.actions.githubusercontent.com` not in the host allowlist;
  `gh run view --log` fails with EOF).
- **Annotations are queryable only AFTER the job completes:**
  `gh api repos/<owner>/<repo>/check-runs/<jobId>/annotations --paginate`
  jobId from `gh api .../actions/runs/<runId>/jobs` (note: job `name` is
  `train` or `TPU session (dispatch only)`; use `.jobs[0].id`).
- Surfaced lines: `TRAIN_METRICS_JSON`, `GEN_JSON`/`GEN_SKIP`/`GEN_FAILED`,
  `EDGE_JSON`/`EDGE_FAILED`, `[restore]`/`[resume]`/`[plan]`, quota,
  kernel-files listing, pre-push status.
- Run inventory: `gh run list --limit 5` (+ `--workflow=train-tpu.yml`).
- Kaggle status has no creds in the sandbox — everything comes via annotations.

## 6. Cross-session resume — the pivotal open question

**Problem found 2026-12-18:** Kaggle gives every session an EMPTY
`/kaggle/working` (v7/v8/v9 all showed plan `[0,2000]`). Fix shipped:
`_restore_prior_output()` in `train.py::main()` (before spawn) runs
`kaggle kernels output <slug> -p /kaggle/working` when `recover()` finds
nothing locally; the slug is **baked into the bundle** by run scripts
(marker `TROC_KERNEL_SLUG = ""` → stamped, because only `code_file` reaches
the kernel); `enable_internet: true` in kernel metadata.

**What happened:** pull runs (rc=0, ~2 s) but `[restore] working now: []` —
nothing arrived, `[resume] no checkpoint — starting fresh` (v11 and v12).
Evidence puzzle: `kaggle kernels files` shows 7 root files (867/865/832/831/844 B)
while `kaggle kernels output` (used by the pull) returns empty for the latest
version. Hypotheses to test, in order:
1. `kernels output` fetches **only the latest version's output** and v11's
   output commit was empty/lagged (`kernels files` merges versions).
2. Output capture may exclude subdirs (`checkpoints/ckpt-*/`) — if so, flatten
   checkpoints to root FILES (`ckpt-000002000.state.pt` + `.meta.json`).
3. Session output commit lag (observed ~8–40 min) — pull at session START of
   the next session may still race it; the `[restore] working now: [...]`
   inventory line (added `ed0debd`) is the instrument that answers all of this.

**Next data point:** the first session after this merge (v13) pulls v12's
output — read its `[restore] working now:` line in annotations. If files
arrive → resume works → metrics must show `steps:[2000,7000]` (non-zero start)
and loss continues below ~5.36. If empty → hypotheses 1/2 confirmed →
flatten checkpoint layout in `troc/checkpoint.py` (keep tests green) and/or
investigate `kernels output` semantics.

## 7. Generation & edge export (phone)

- GEN: session-end block → `GEN_JSON:[{"prompt":"The history of Nepal",…},
  {"prompt":"In machine learning, a transformer",…}]`, 80 tokens,
  `TROC_GEN_LEN`, temperature 0.8, seeded. Prompts ids = RESERVED + sp.encode,
  decode `i-RESERVED`. sentencepiece auto-pip-installs if missing (internet on).
  **The `_RES` alias bug (bundle strips `from troc.… import …`) is fixed in
  `9a223ac` — GEN has never yet succeeded on Kaggle; verify on v13.**
- EDGE: `TROC_EXPORT_ONNX=1` default → `WORK/edge/{troc_edge.onnx,
  troc_edge.int8.onnx, edge_meta.json}` + `EDGE_JSON`. Real-arch verified
  locally: float graph (1,2048,33024) finite, **int8 = 268,376,449 B (~256 MB)**,
  max|Δ|=0.076. Export block runs AFTER metrics/heartbeat so an OOM can't
  kill session results; scripts sleep 45 s before the final log fetch to
  capture it.
- **Phone answer (user asked):** 8 GB OPPO A93 runs TROC-S easily
  (265M ≈ 265 MB int8) and TROC-M by design (int4 ≈1.0–1.1 GB). Caveats:
  no Android wrapper yet (ONNX Runtime / llama.cpp packaging is the remaining
  step), Snapdragon 662 CPU → a few tok/s (TROC-S) / 1–3 tok/s (TROC-M int4);
  phones infer only, never train.

## 8. Tricks & gotchas (hard-won — do not relearn)

**Kaggle**
- Push uploads ONLY `code_file` → always `bundle_spike.py` first; the bundle
  **strips every `from troc.… import …` line** → aliases (`import X as Y`)
  silently die in the kernel (the GEN `_RES` NameError). Use bare names that
  the chunks define at top level.
- Slug must be stamped into the bundle (`TROC_KERNEL_SLUG`) — no env/metadata
  reaches the kernel.
- `kaggle kernels output` = latest version only (suspect); `kernels files` =
  merged listing. Session working dir starts EMPTY (no restore-at-start).
- One batch TPU session per account → while QUEUED/RUNNING, pushing is
  rejected or kills the session: pre-status first, never push blind.
- `kt()` timeout wrapper on every kaggle call (CLI has multi-hour hangs);
  `pip install kaggle six` (six is a missing dep); kaggle lives in `.venv/bin`.
- Quota refusal can arrive with either exit code → grep the message before
  bailing on `$PUSH_CODE`.

**GitHub Actions**
- **GITHUB_TOKEN cannot push to this repo** — every self-push failed
  (`auto-continue: push rejected — chain broken`, even with reset-to-tip FF
  commits; `permissions: contents: write` present, no rulesets, dry-run from
  a personal token succeeds). Hence: cron heartbeat, never git self-push.
- Pending runs in a concurrency group are **cancelled by any newer arrival**
  (running ones are never cancelled) → pushing while a run is pending
  supersedes it; keep only what you intend.
- `workflow_dispatch` via the integration token = 403; pushes are the only
  trigger from the sandbox → "self-trigger" = push that touches the
  workflow's own paths.
- Annotations only after job completion; job logs blocked (host allowlist).
- `gh auth` lapses (401 or unauth 60/hr IP limit) after long gaps — it
  self-recovers in ~10–60 min; slow your polling (5-min checks) so failed
  calls don't burn the IP budget. Check `gh api /user`.
- Job timeouts: train 240 min, TPU 330 min — poll budgets are clamped to fit.

**Shell**
- `set -euo pipefail` is disabled **inside functions called from `if`/`||`**
  → every step must fail loudly itself (`cmd || { echo ::error…; exit 1; }`);
  otherwise failures fall through to success echoes (this caused a whole
  chain of false "successor queued" notices).
- Never nest heredocs with the same delimiter (`<<'PY'` inside `<<'PY'`
  truncates the outer script) — use `edit_file` or a temp script file.
- `[ … ] && assign` at top level is errexit-safe in bash (AND-list exemption)
  but use `if` for clarity; `if [ … ]; then X; fi` always.
- `git fetch origin <branch>` updates only FETCH_HEAD — use the explicit
  refspec `+refs/heads/B:refs/remotes/origin/B` if you need the tracking ref.

**Workspace/session**
- Workspace resets happen: `.venv` wiped (rebuild: `python3 -m venv .venv &&
  pip install -r requirements-dev.txt`, no torch needed — tests importorskip),
  and git can be reset to the branch base with a dirty overlay →
  `git fetch` + `git reset --hard origin/<branch>` (everything lives on origin).
- Before pushing: `bash -n` both scripts, `scripts/validate_yaml.py` (9 YAMLs),
  `.venv/bin/pytest -q`, `bundle_spike.py` + `py_compile` (AST-parses the
  flatten — catches duplicate top-level names).
- CI has **no torch** → torch tests must `pytest.importorskip` at function
  level; verify with the light venv, not a fake `__import__` hack.
- Push only to the session branch `arena/cdbe6770-troc` (session identity).

**Tests/infra trivia**
- `_NoAmp` must be passed as a FACTORY (`lambda: mod._NoAmp()`), not instance.
- `train_tokenizer()` returns a path → `load_tokenizer(path)` first.
- `cfg.validate()` returns None (don't assert on it).
- `gh workflow run` 404/403; `gh run cancel` 403; `gh variable` subcommand
  missing in this gh build; repo variables API 403.
- Actions log zips: `results-receiver.actions.githubusercontent.com` blocked.

## 9. Ranked next steps

1. **Confirm resume (v13):** after this merge the first session pushes with
   fresh quota — read its `[restore] working now:` + `[resume]` lines and
   `steps:[…]` in metrics. Non-zero start = resume working = training finally
   compounds. Empty pull → flatten checkpoint layout (§6) and retest.
2. **Confirm GEN + EDGE on Kaggle** (fixed code never observed there yet) —
   expect `GEN_JSON` with near-garbage text at ~5.36 loss (normal) and
   `EDGE_JSON` with ~256 MB int8.
3. **Let TPU wait-chain run** (hourly cron + queued request). When capacity
   arrives the kernel auto-starts; harvest TPU metrics — the user's explicit
   "use TPU" ask is blocked only on Kaggle capacity, quota is untouched.
4. **Train TROC-S to tier target** (~one quota-week of tokens, sessions now
   chain automatically), then Phase 3/4: dense→MoE conversion → TROC-M
   (ARCH §3 numbers, 10–14B tokens).
5. Optional: eval manifest for `EVAL_SKIP` (needs corpus v1.1 rebuild);
   Android wrapper for the ONNX int8; ROADMAP/ARCH quota-row docs update
   (user previously said docs are out of scope unless asked).

## 10. Key commands

```bash
gh run list --limit 5                       # run inventory
gh run list --workflow=train-tpu.yml --limit 3
JID=$(gh api repos/zarodugan-alt/Troc/actions/runs/<runId>/jobs --jq '.jobs[0].id')
gh api repos/zarodugan-alt/Troc/check-runs/$JID/annotations --paginate \
  --jq '.[] | "["+.annotation_level+"] "+.message'   # after job completion
git fetch origin "+refs/heads/arena/cdbe6770-troc:refs/remotes/origin/arena/cdbe6770-troc"
.venv/bin/pytest -q && .venv/bin/python scripts/validate_yaml.py
python3 scripts/bundle_spike.py kernels/train/train.py /tmp/tf.py && python3 -m py_compile /tmp/tf.py
```

Run history highlights: `49854655313` (first full run), `49904345982`,
`50196039288` (diagnostics), `50198874266`/`50203620596` (TPU wait stages),
`50293736254` (v12 + restore inventory), `50352034831`/`50352034801`
(the push-rejection evidence that killed self-push).
