# Secrets setup

This repo never sees, prints, or stores secret *values*. GitHub stores them
encrypted; workflows receive them only as masked env vars; this agent's
integration token cannot read them at all (verified: `gh secret list` → 403).

## Required for the Kaggle loop

1. **Kaggle API token**
   - Go to https://www.kaggle.com → **Account → API → Create New Token**
   - This downloads `kaggle.json` containing `username` and a `key`
     (current keys are `KGAT…`-prefixed). Do **not** commit it.
2. **Add to GitHub**
   - Repo → **Settings → Secrets and variables → Actions → New repository secret**
   - Add exactly two secrets:
     - `KAGGLE_USERNAME` = the username from `kaggle.json`
       (the handle in `kaggle.com/<handle>` — **not** your display name)
     - `KAGGLE_KEY` = the key from `kaggle.json` — modern `KGAT…` tokens are
       fine here: the pipeline detects them and also writes
       `~/.kaggle/access_token`, which is the path the current kaggle CLI prefers
   - Optional: `KAGGLE_API_TOKEN` — if you prefer to store the token under its
     own name instead of `KAGGLE_KEY`

**401 troubleshooting:** if the Secrets Liveness/Kaggle checks fail with
"Authentication required…" *after* confirming both secrets are set, Kaggle
rejected the **values** (not the names). Regenerate the token at
kaggle.com/settings/api, update `KAGGLE_KEY`, and double-check
`KAGGLE_USERNAME` is the exact Account-page username.

## Optional (teacher upgrade)

- `TEACHER_API_KEY` — enables the autonomous first-pass teacher job later
  (Phase 7). Leave unset while we run semi-auto (teacher = review in-session).

## Verify without exposing values

- Run the **Secrets Liveness** workflow (Actions → Secrets Liveness → Run
  workflow). It checks *emptiness only* and reports:
  - ✅ `KAGGLE_USERNAME` / `KAGGLE_KEY` present
  - ⚠️ `TEACHER_API_KEY` optional, not set
  - ❌ missing required secrets → job fails with this file as the fix guide.
- Locally: `scripts/check_secrets.sh` (fails if required secrets absent from
  the environment — never prints values).

## Rules

- Secrets never go into kernels, notebooks, logs, or config files.
- Kaggle kernels authenticate via the platform's session auth for dataset
  operations — no keys are written inside notebooks.
- Rotate the Kaggle token if it ever appears in a log or commit.
