"""Reference model tests — require torch (auto-skip in CI without it)."""

import pytest

torch = pytest.importorskip("torch", reason="torch not installed (spikes run it on Kaggle)")

from troc.config import RESERVED
from tiny_helpers import make_batch  # noqa: E402


def test_dense_forward_shapes():
    from troc.model import TROCTiny, tiny_config

    torch.manual_seed(0)
    cfg = tiny_config()
    model = TROCTiny(cfg)
    ids, targets = make_batch(b=2, t=32, vocab=cfg.vocab_size)
    out = model(ids, targets=targets)
    assert out["logits"].shape == (2, 32, cfg.vocab_size)
    assert torch.isfinite(out["loss"])


def test_determinism_in_eval():
    from troc.model import TROCTiny, tiny_config

    torch.manual_seed(0)
    cfg = tiny_config()
    model = TROCTiny(cfg).eval()
    ids, _ = make_batch(b=1, t=16, vocab=cfg.vocab_size)
    with torch.no_grad():
        a = model(ids)["logits"]
        b = model(ids)["logits"]
    assert torch.equal(a, b)


def test_moe_forward_and_topk():
    from troc.model import MoEFFN, TROCTiny, tiny_config

    torch.manual_seed(0)
    cfg = tiny_config(moe_enabled=True, n_experts=8, top_k=2, expert_d_ff=64, shared_d_ff=128)
    model = TROCTiny(cfg)
    ids, targets = make_batch(b=2, t=24, vocab=cfg.vocab_size)
    out = model(ids, targets=targets)
    assert torch.isfinite(out["loss"])
    assert "z_loss" in out and torch.isfinite(out["z_loss"])

    ffn = MoEFFN(cfg)
    x = torch.randn(2, 8, cfg.d_model)
    y = ffn(x)
    assert y.shape == x.shape


def test_router_conditioning_hook_changes_routing():
    """§10.3: cond_proj is zero-inert at init; a nonzero cond_proj changes logits."""
    from troc.model import MoEFFN, tiny_config

    torch.manual_seed(0)
    cfg = tiny_config(moe_enabled=True, n_experts=8, top_k=2,
                      expert_d_ff=64, shared_d_ff=128)
    ffn = MoEFFN(cfg).eval()
    # SwiGLU.down is zero-init by design → FFN output would be identically 0
    # and no routing change could ever show. Randomize only the down projs
    # (cond_proj must stay zero for the first assertion).
    from troc.model import SwiGLU
    with torch.no_grad():
        for m in ffn.modules():
            if isinstance(m, SwiGLU):
                m.down.weight.normal_(0, 0.02)
    x = torch.randn(2, 8, cfg.d_model)
    cond = torch.randn(2, cfg.cond_dim)

    with torch.no_grad():
        base = ffn(x)                                   # cond_proj.weight == 0 → inert
        same = ffn(x, cond=cond)
        assert torch.allclose(base, same), "zero cond_proj must be a no-op"

        ffn.cond_proj.weight.normal_(0, 0.1)            # now conditioning is active
        changed = ffn(x, cond=cond)
        assert not torch.allclose(base, changed), "active cond_proj must change output"


def test_set_module_conditioning_freezes_base():
    from troc.model import TROCTiny, tiny_config

    cfg = tiny_config(moe_enabled=True, n_experts=4, top_k=2,
                      expert_d_ff=64, shared_d_ff=128)
    model = TROCTiny(cfg)
    model.set_module_conditioning_enabled(False)
    for blk in model.blocks:
        assert blk.ffn.cond_proj.weight.requires_grad is False
    model.set_module_conditioning_enabled(True)
    for blk in model.blocks:
        assert blk.ffn.cond_proj.weight.requires_grad is True


def test_reserved_rows_exist_in_embeddings():
    from troc.model import TROCTiny, tiny_config

    cfg = tiny_config()
    model = TROCTiny(cfg)
    assert model.embed.num_embeddings == cfg.vocab_size >= RESERVED
    # reserved ids indexable (they are plain rows until modules use them)
    ids = torch.arange(0, 16).unsqueeze(0)
    _ = model.embed(ids)


def test_window_vs_global_masks_differ():
    """A local layer must ignore distant tokens; a global layer must not."""
    from troc.model import Attention, tiny_config

    torch.manual_seed(0)
    cfg = tiny_config(n_layers=2, global_every=2, window=8, d_model=64,
                      n_heads=2, n_kv_heads=2, head_dim=32)
    attn = Attention(cfg).eval()
    # o.weight is zero-init by design → attention output would be identically 0
    # for every mask. Randomize it so the mask actually shapes the output.
    import torch.nn as nn
    nn.init.normal_(attn.o.weight, std=0.02)
    T = 32
    x = torch.randn(1, T, cfg.d_model)
    cos, sin, rot = __import__("troc.model", fromlist=["build_rope"]).build_rope(
        cfg.head_dim, cfg.rope_fraction, cfg.rope_theta, T, "cpu", x.dtype)

    with torch.no_grad():
        y_local = attn(x, window=8, cos=cos, sin=sin, rot_dim=rot)
        y_global = attn(x, window=0, cos=cos, sin=sin, rot_dim=rot)

    # perturb token 0 only; local layer at position 31 must be unaffected
    x2 = x.clone()
    x2[0, 0] += 10.0
    with torch.no_grad():
        y_local2 = attn(x2, window=8, cos=cos, sin=sin, rot_dim=rot)
        y_global2 = attn(x2, window=0, cos=cos, sin=sin, rot_dim=rot)

    assert torch.allclose(y_local[0, 31], y_local2[0, 31], atol=1e-5)
    assert not torch.allclose(y_global[0, 31], y_global2[0, 31], atol=1e-3)
