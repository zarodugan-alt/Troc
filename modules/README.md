# TROC Module Registry

**Zero modules live here until Base v1.0 is frozen** (docs/ARCHITECTURE.md §10).
This directory defines the *contract* so modules can be added later as pure
data — no architecture changes, no redesign.

```
modules/
├── README.md            ← this file
├── module.schema.yaml   ← field contract (validated by troc.modules.load_module)
└── <module-id>/         ← future: one dir per cartridge
    ├── module.yaml
    └── weights/…        ← lora/expert_pack payloads (or release assets)
```

## Rules

1. **Base binding** — every module declares `base_compat: <name>@<ckpt>`;
   weighted modules only load against that exact frozen base (§10.6).
2. **Signed** — weighted modules require `checksum: sha256:…`.
3. **Licensed** — `data_licenses` mandatory for every module (including
   prompt modules).
4. **Eval card** — publish skill gain *and* cross-module interference before
   a module is registered.
5. **Reserved activation tokens** — `<|mod:NN|>` only (ids 16–79).
6. **Bundles** — at most 2–3 simultaneous weighted modules (interference).
7. **No arbitrary URL loading** — registry only (runtime weight loading is a
   trust boundary; vLLM/llama.cpp docs agree).

## Factory cadence

One module per quota slice: a T1 LoRA trains in a single Kaggle session
(teacher curates data → module job → eval card → register).
