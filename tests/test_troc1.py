"""TROC-1 backbone (troc.backbone) — the full ARCH §3 model, verified.

Torch-gated like test_model.py: these skip when torch is absent.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed (spikes run it on Kaggle)")

from troc.backbone import MLAAttention, TROC1, TROC1MoE, troc_m_config  # noqa: E402
from troc.config import RESERVED, ModelConfig, derive_expert_groups  # noqa: E402


def small_cfg(**ov) -> ModelConfig:
    """Structurally complete TROC-1: MLA global layer + summaries + MoE + MTP."""
    base = dict(
        name="troc1-small",
        d_model=64, n_layers=6, n_heads=4, n_kv_heads=2, head_dim=16,
        d_ff=128, window=16, global_every=6, rope_fraction=0.5,
        vocab_size=RESERVED + 512, cond_dim=8, logit_softcap=20.0,
        moe_enabled=True, n_experts=4, top_k=2,
        expert_d_ff=24, shared_d_ff=48,
        mla_latent_dim=32, chunk_size=8, indexer_every=4,
        mtp_heads=2,
    )
    base.update(ov)
    return ModelConfig(**base)


def batch(b=2, t=48, vocab=RESERVED + 512, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(512, vocab, (b, t), generator=g)


def stimulate(model: TROC1) -> TROC1:
    """Randomize the by-design zero-init output projections (attn.o,
    ffn.down) so one-shot tests see real signal through every path —
    the same trick the reference-model tests use."""
    from troc.model import Attention, SwiGLU

    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, SwiGLU):
                m.down.weight.normal_(0.0, 0.02)
            elif isinstance(m, (Attention, MLAAttention)):
                m.o.weight.normal_(0.0, 0.02)
    return model


# --------------------------------------------------------------------------- #
# spec envelope — exact counts vs the ARCH §3 worked math (meta device)
# --------------------------------------------------------------------------- #
def test_troc_m_matches_spec_envelope():
    cfg = troc_m_config()
    cfg.validate()
    with torch.device("meta"):
        model = TROC1(cfg)
    rep = model.param_report()

    # ARCH §3 worked math: attn ≈84M, shared ≈150–200M, routed ≈1.6B,
    # total ≈1.85–2B (+embed/MTP), active ≈330–450M (+embeddings)
    assert 80e6 <= rep["attention"] <= 90e6, rep["attention"]
    assert 145e6 <= rep["ffn_shared"] <= 205e6, rep["ffn_shared"]
    assert 1.55e9 <= rep["ffn_routed"] <= 1.70e9, rep["ffn_routed"]
    assert 1.85e9 <= rep["total"] <= 2.30e9, rep["total"]
    assert 3.3e8 <= rep["active_core"] <= 5.5e8, rep["active_core"]
    assert 400e6 <= rep["active"] <= 560e6, rep["active"]
    # top-k share is actually counted (active < total, routed_active < routed)
    assert rep["ffn_routed_active"] * 16 == rep["ffn_routed"]  # top-2 of 32
    assert rep["active"] < rep["total"]
    # stable onion-ring expert groups live in the config (§10.7)
    assert cfg.expert_groups == derive_expert_groups(32)
    assert sorted(set(cfg.expert_groups)) == [0, 1, 2]


def test_layer_pattern_and_attention_types():
    cfg = troc_m_config()
    with torch.device("meta"):
        model = TROC1(cfg)
    globals_ = [i for i in range(32) if cfg.is_global_layer(i)]
    assert globals_ == [5, 11, 17, 23, 29]          # 5 local : 1 global
    for i in range(32):
        assert isinstance(model.blocks[i].attn, MLAAttention) == (i in globals_)
        assert model.blocks[i].is_mla == (i in globals_)
    # 5 global layers, indexer_every=4 → 2 shared indexers (IndexShare)
    assert len(model.indexers) == 2


# --------------------------------------------------------------------------- #
# dense parity: TROC1 must stay byte-compatible with the TROCTiny reference
# --------------------------------------------------------------------------- #
def test_dense_troc1_matches_troc_tiny_reference():
    from troc.model import TROCTiny, tiny_config

    cfg = tiny_config()                      # dense, no MLA, no MTP
    torch.manual_seed(123)
    ref = TROCTiny(cfg)
    torch.manual_seed(123)
    mine = TROC1(cfg)
    ids = batch(b=2, t=24, vocab=cfg.vocab_size, seed=5)
    ref.eval(), mine.eval()
    with torch.no_grad():
        a = ref(ids)["logits"]
        b = mine(ids)["logits"]
    assert torch.equal(a, b), "TROC1 dense path diverged from TROCTiny"


# --------------------------------------------------------------------------- #
# forward / backward / aux losses
# --------------------------------------------------------------------------- #
def test_forward_backward_small():
    cfg = small_cfg()
    model = stimulate(TROC1(cfg))
    assert len(model.mtp_heads) == cfg.mtp_heads
    ids = batch(vocab=cfg.vocab_size)
    out = model(ids, targets=ids)

    assert torch.isfinite(out["loss"])
    assert "z_loss" in out and out["z_loss"].requires_grad
    assert "mtp_loss" in out and out["mtp_loss"].requires_grad
    assert out["logits"].shape == (2, 48, cfg.vocab_size)

    out["loss"].backward(retain_graph=True)
    # everything that participated must have grads (cond_proj excluded: c
    # never passed; experts excluded: dispatch coverage is batch-dependent)
    missing = [
        n for n, p in model.named_parameters()
        if p.requires_grad and p.grad is None
        and "cond_proj" not in n and ".experts." not in n
    ]
    assert missing == []
    assert model.mtp_heads[0].proj.weight.grad is not None
    # with stimulated projections the signal is real, not all-zero
    assert float(model.embed.weight.grad.abs().sum()) > 0
    assert float(model.blocks[0].attn.o.weight.grad.abs().sum()) > 0
    # z-loss genuinely reaches the router through the returned output
    g = torch.autograd.grad(
        out["z_loss"], model.blocks[5].ffn.router.weight, retain_graph=True
    )
    assert g[0] is not None and torch.isfinite(g[0]).all()


def test_causality_with_chunk_summaries():
    """Perturbing the last token must not move any earlier logit — the
    chunk-summary extension is the risky part, so it gets a direct test."""
    cfg = small_cfg()
    model = stimulate(TROC1(cfg)).eval()
    ids = batch(b=1, t=64, vocab=cfg.vocab_size, seed=3)
    pert = ids.clone()
    pert[0, -1] = 512 + (int(pert[0, -1]) - 512 + 1) % (cfg.vocab_size - 512)
    with torch.no_grad():
        base = model(ids)["logits"]
        out = model(pert)["logits"]
    assert not torch.equal(ids, pert)
    assert torch.allclose(base[0, :63], out[0, :63], atol=1e-5), (
        "prefix logits changed — future information leaked"
    )


def test_router_bias_ema_moves_and_stays_normalized():
    cfg = small_cfg()
    model = TROC1(cfg)                        # train mode by default
    ids = batch(vocab=cfg.vocab_size, seed=1)
    ffn = model.blocks[5].ffn
    b0 = ffn.router_bias.clone()
    for _ in range(3):
        model(ids, targets=ids)
    assert not torch.equal(b0, ffn.router_bias), "aux-free bias never updated"
    ema = ffn.load_ema
    assert torch.all(ema > 0)
    assert abs(float(ema.sum()) - 1.0) < 1e-4  # stays a distribution
    # update is ruled (no grad path): bias is a buffer, not a parameter
    assert not any(n.endswith("router_bias") for n, _ in model.named_parameters())


def test_conditioning_inert_then_active():
    cfg = small_cfg()
    ffn = TROC1MoE(cfg).eval()
    # zero-init down projs would make every output identically 0 (§3 design)
    from troc.model import SwiGLU

    with torch.no_grad():
        for m in ffn.modules():
            if isinstance(m, SwiGLU):
                m.down.weight.normal_(0.0, 0.02)
    x = torch.randn(2, 8, cfg.d_model)
    cond = torch.randn(2, cfg.cond_dim)
    with torch.no_grad():
        base, _ = ffn(x)
        same, _ = ffn(x, cond=cond)
        assert torch.allclose(base, same), "zero cond_proj must be a no-op"
        ffn.cond_proj.weight.normal_(0, 0.1)
        changed, _ = ffn(x, cond=cond)
        assert not torch.allclose(base, changed), "active cond must change output"


def test_grad_checkpoint_preserves_z_grad_and_matches_dense():
    """grad_checkpoint=True must produce the SAME router grads as the
    non-checkpointed run — proves the z-loss gradient survives recompute
    and the EMA bias update is never double-applied."""
    cfg = small_cfg()
    ids = batch(vocab=cfg.vocab_size, seed=9)
    torch.manual_seed(7)
    m1 = TROC1(cfg)
    torch.manual_seed(7)
    m2 = TROC1(cfg)
    m2.grad_checkpoint = True

    l1 = m1(ids, targets=ids)["loss"]
    l1.backward()
    l2 = m2(ids, targets=ids)["loss"]
    l2.backward()
    assert torch.allclose(l1.detach(), l2.detach(), rtol=1e-5, atol=1e-6)
    g1 = m1.blocks[5].ffn.router.weight.grad
    g2 = m2.blocks[5].ffn.router.weight.grad
    assert g1 is not None and g2 is not None
    assert torch.allclose(g1, g2, rtol=1e-4, atol=1e-7), (
        "checkpointed z-loss/bias path diverged from dense"
    )


def test_checkpoint_roundtrip():
    cfg = small_cfg()
    ids = batch(vocab=cfg.vocab_size, seed=2)
    m = TROC1(cfg)
    with torch.no_grad():
        ref = m(ids)["logits"]
    import io

    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    buf.seek(0)
    m2 = TROC1(cfg)
    m2.load_state_dict(torch.load(buf, weights_only=True), strict=True)
    with torch.no_grad():
        out = m2(ids)["logits"]
    assert torch.equal(ref, out)


# --------------------------------------------------------------------------- #
# generate() — KV-cached decode
# --------------------------------------------------------------------------- #
def test_generate_cache_matches_full_forward_greedy():
    """The cached decode must produce byte-identical greedy tokens to
    re-running the full forward over the whole prefix every step."""
    cfg = small_cfg()
    model = stimulate(TROC1(cfg)).eval()
    prompt = batch(b=1, t=12, vocab=cfg.vocab_size, seed=4)
    with torch.no_grad():
        gen = model.generate(prompt, max_new_tokens=8, temperature=0.0)
        ref = prompt.clone()
        for _ in range(8):
            lg = model(ref)["logits"][:, -1, :]
            ref = torch.cat([ref, lg.argmax(dim=-1, keepdim=True)], dim=1)
    assert gen.shape == (1, 12 + 8)
    # crosses window=16 (eviction) and chunk=8 (summary materialization)
    assert torch.equal(gen, ref), f"cached {gen.tolist()} != full {ref.tolist()}"


def test_generate_seeded_sampling_deterministic_and_eos():
    cfg = small_cfg()
    model = stimulate(TROC1(cfg)).eval()
    prompt = batch(b=1, t=8, vocab=cfg.vocab_size, seed=6)
    a = model.generate(prompt, max_new_tokens=10, temperature=0.8,
                       top_k=20, seed=123)
    b = model.generate(prompt, max_new_tokens=10, temperature=0.8,
                       top_k=20, seed=123)
    assert torch.equal(a, b)                      # seeded sampling reproducible
    assert a.shape == (1, 18)
    # any in-vocab id is legal output (reserved specials included)
    assert 0 <= int(a.min()) and int(a.max()) < cfg.vocab_size
    # eos stops early: first generated token of the deterministic run
    first = a[:, 8:9]
    c = model.generate(prompt, max_new_tokens=10, temperature=0.8,
                       top_k=20, seed=123, eos_id=int(first[0, 0]))
    assert c.shape == (1, 9)
    assert torch.equal(c[:, :9], a[:, :9])


def test_generate_dense_without_mla():
    """Plain-cache path (local + full-causal global layers, no summaries)."""
    cfg = small_cfg(moe_enabled=False, mla_latent_dim=0,
                    chunk_size=0, mtp_heads=0)
    model = stimulate(TROC1(cfg)).eval()
    prompt = batch(b=2, t=10, vocab=cfg.vocab_size, seed=8)
    out = model.generate(prompt, max_new_tokens=5)
    assert out.shape == (2, 15)
    with torch.no_grad():
        ref = prompt.clone()
        for _ in range(5):
            lg = model(ref)["logits"][:, -1, :]
            ref = torch.cat([ref, lg.argmax(dim=-1, keepdim=True)], dim=1)
    assert torch.equal(out, ref)


def test_forward_cache_rejects_targets():
    cfg = small_cfg()
    model = TROC1(cfg)
    ids = batch(vocab=cfg.vocab_size)
    with pytest.raises(ValueError, match="decode-only"):
        model(ids, targets=ids, cache=model.new_cache())


# --------------------------------------------------------------------------- #
# YaRN + adapter hooks + validation
# --------------------------------------------------------------------------- #
def test_yarn_scale1_identical_scale2_extends():
    from troc.model import build_rope

    a = build_rope(64, 0.5, 10000.0, 32, "cpu", torch.float32)
    b = build_rope(64, 0.5, 10000.0, 32, "cpu", torch.float32,
                   scaling="yarn", scale=1.0)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2]
    c = build_rope(64, 0.5, 10000.0, 32, "cpu", torch.float32,
                   scaling="yarn", scale=4.0)
    assert not torch.allclose(a[0], c[0])
    assert torch.isfinite(c[0]).all() and torch.isfinite(c[1]).all()


def test_adapter_hook_paths_resolve():
    cfg = small_cfg()
    model = TROC1(cfg)
    mods = set(dict(model.named_modules()))
    # frozen manifest targets (§10.2) exist on MLA + MoE layers
    for t in ("attn.q", "attn.k", "attn.v", "attn.o"):
        assert any(n.endswith(t) for n in mods), t
    assert "blocks.5.attn.k" in mods      # MLA compressor carries the 'k' hook
    assert "blocks.5.ffn.shared.gate" in mods
    assert "blocks.5.ffn.experts.0.down" in mods
    # dense fallback resolves ffn.{gate,up,down} directly
    dense = TROC1(small_cfg(moe_enabled=False, mla_latent_dim=0,
                            chunk_size=0, mtp_heads=0))
    dmods = set(dict(dense.named_modules()))
    for t in ("ffn.gate", "ffn.up", "ffn.down"):
        assert any(n.endswith(t) for n in dmods), t
    # reserved embedding rows still exist
    assert model.embed.num_embeddings == cfg.vocab_size >= RESERVED


def test_config_validation_extras():
    with pytest.raises(ValueError, match="chunk_size>0 requires"):
        ModelConfig(chunk_size=8, mla_latent_dim=0).validate()
    with pytest.raises(ValueError, match="chunk_size must be <= window"):
        ModelConfig(mla_latent_dim=32, chunk_size=64, window=16).validate()
    with pytest.raises(ValueError, match="expert_groups length"):
        ModelConfig(moe_enabled=True, n_experts=4, expert_groups=[0, 1]).validate()
    with pytest.raises(ValueError, match="onion-ring"):
        ModelConfig(moe_enabled=True, n_experts=4,
                    expert_groups=[0, 1, 2, 7]).validate()
    with pytest.raises(ValueError, match="mtp_heads"):
        ModelConfig(mtp_heads=9).validate()
    with pytest.raises(ValueError, match="rope_scaling"):
        ModelConfig(rope_scaling="linear").validate()


def test_troc1_trainer_config_fits_tpu_envelope():
    """troc1-mid is the Kaggle TPU trainer config (ARCH §8 RUN_TPU):
    ~372M total → AdamW fp32 (16 B/param: weights+grads+2 moments)
    ≈ 6 GB, inside one v5e-8 chip's 16 GB HBM."""
    from troc.backbone import troc1_config

    cfg = troc1_config()
    cfg.validate()
    assert cfg.mla_latent_dim > 0 and cfg.mtp_heads == 2   # real TROC1 shape
    with torch.device("meta"):
        m = TROC1(cfg)
    rep = m.param_report()
    assert 3.4e8 <= rep["total"] <= 4.3e8, rep["total"]
    assert 1.7e8 <= rep["active"] <= 2.7e8, rep["active"]
    assert rep["total"] * 16 <= 7.5e9          # optimizer state < 7.5 GB
