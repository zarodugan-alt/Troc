"""Atomic checkpoint + heartbeat primitives (the kill-test's building blocks)."""

import json

import pytest

from troc.checkpoint import (
    CheckpointMeta,
    atomic_write_json,
    is_valid_checkpoint,
    load_state,
    publish_flat_checkpoint,
    read_heartbeat,
    recover,
    restore_flat_checkpoints,
    save_checkpoint,
    sweep_stale_tmp,
    write_heartbeat,
)


def _torch_or_skip():
    return pytest.importorskip("torch", reason="torch not installed — meta/atomic tests still run")


def _meta(step: int, loss: float = 1.0) -> CheckpointMeta:
    return CheckpointMeta(
        step=step, tokens_seen=step * 512, config_hash="deadbeefdeadbeef",
        git_sha="abc123", backend="cpu", loss=loss,
    )


def test_meta_roundtrip():
    m = _meta(7, loss=2.5)
    assert CheckpointMeta.from_json(m.to_json()) == m


def test_atomic_write_no_partial(tmp_path):
    p = tmp_path / "x.json"
    atomic_write_json(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    assert not (p.with_name(p.name + ".tmp")).exists()   # tmp renamed away


def test_save_and_recover(tmp_path):
    torch = _torch_or_skip()
    root = tmp_path / "ckpts"
    save_checkpoint(root / "ckpt-001", _meta(1), state={"w": torch.zeros(3)})
    save_checkpoint(root / "ckpt-002", _meta(2), state={"w": torch.ones(3)})
    got = recover(root)
    assert got is not None
    path, meta = got
    assert meta.step == 2 and path.name == "ckpt-002"
    state = load_state(path)
    assert torch.equal(state["w"], torch.ones(3))


def test_flat_checkpoint_roundtrip_without_torch(tmp_path):
    """Root-level Kaggle output files rebuild the normal nested layout."""
    root = tmp_path / "work" / "checkpoints"
    flat = tmp_path / "work"
    ckpt = root / "ckpt-0000042"
    ckpt.mkdir(parents=True)
    (ckpt / "state.pt").write_bytes(b"checkpoint-payload")
    (ckpt / "meta.json").write_text(_meta(42).to_json())

    publish_flat_checkpoint(ckpt, flat)
    # Simulate Kaggle returning only root-level files, not nested directories.
    import shutil
    shutil.rmtree(ckpt)
    assert restore_flat_checkpoints(flat, root) == [42]
    got = recover(root)
    assert got is not None and got[1].step == 42
    assert (got[0] / "state.pt").read_bytes() == b"checkpoint-payload"


def test_crash_before_meta_is_not_committed(tmp_path):
    """Kill between state-write and meta-write → checkpoint must be ignored."""
    torch = _torch_or_skip()
    root = tmp_path / "ckpts"
    d = root / "ckpt-broken"
    d.mkdir(parents=True)
    torch.save({"w": torch.zeros(2)}, d / "state.pt")     # state exists…
    # …but no meta.json (crash) → not a valid checkpoint
    assert not is_valid_checkpoint(d)
    assert recover(root) is None


def test_stale_tmp_ignored_and_swept(tmp_path):
    torch = _torch_or_skip()
    root = tmp_path / "ckpts"
    save_checkpoint(root / "ckpt-001", _meta(1), state={"w": torch.zeros(2)})
    stale = root / "ckpt-001" / "state.pt.tmp"
    stale.write_bytes(b"partial garbage from a killed session")
    got = recover(root)
    assert got is not None and got[1].step == 1          # unaffected
    assert sweep_stale_tmp(root) == 1
    assert not stale.exists()


def test_heartbeat_roundtrip(tmp_path):
    hp = tmp_path / "heartbeat.json"
    write_heartbeat(hp, {"step": 10, "loss": 3.2, "backend": "cpu"})
    got = read_heartbeat(hp)
    assert got["step"] == 10 and got["loss"] == 3.2 and "ts" in got
    assert read_heartbeat(tmp_path / "missing.json") is None
