# Curriculum — teacher lesson plans

Teaching lives as **artifacts, not chat memory** (ARCH §9): every training
cycle the teacher writes/updates a lesson plan here, reviews results against
its gates, and issues the next directive as a versioned change.

```
curriculum/
├── README.md
└── templates/
    └── lesson-00.yaml     ← current plan (edit in place; keep history in git)
```

Lifecycle per cycle:

1. Teacher reads: previous lesson plan + heartbeat/metrics + eval report.
2. Teacher updates `lesson-00.yaml` (stage, data mix, LR/recipe, gates).
3. Change lands as a commit/PR — **you approve**, then trigger the run.
4. Results are graded against `gates:`; failure → new lesson with a fix.

Guardrails (ARCH §9, §13-F1): schema-validated configs, mandatory S-tier
canary before any scale-up, spend caps, rollback = revert the commit.
