"""Atomic checkpoints + metric heartbeats (ARCH §8, §13 "day-1 safeguards").

Protocol
--------
* State tensors are written to `<name>.tmp` then renamed (atomic on POSIX).
* `meta.json` is written LAST and acts as the commit marker: a checkpoint
  directory without a parseable `meta.json` is ignored by `recover` (this is
  what survives a Kaggle 12h kill or a SIGKILL mid-write).
* Heartbeats are tiny atomic JSON files pushed every ~10 minutes so the
  teacher can read *partial* runs after a session dies.

The kill-test (train → SIGKILL → resume → loss-continuity) lives in CI;
these primitives are what it exercises.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1


@dataclass
class CheckpointMeta:
    step: int
    tokens_seen: int
    config_hash: str
    git_sha: str
    backend: str                 # cuda-x2 | tpu-v3-8 | cpu
    loss: float | None = None
    created_at: float = field(default_factory=time.time)
    format_version: int = FORMAT_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "CheckpointMeta":
        d = json.loads(s)
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


# --------------------------------------------------------------------------- #
# atomic primitives
# --------------------------------------------------------------------------- #
def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)          # atomic on POSIX


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_bytes(path, json.dumps(obj, indent=2, sort_keys=True).encode())


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(
    ckpt_dir: str | Path,
    meta: CheckpointMeta,
    state: dict[str, Any] | None = None,
) -> Path:
    """Write state (optional) then meta — meta-last = commit marker."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if state is not None:
        import torch  # local: orchestration machines may not have torch

        tmp = ckpt_dir / "state.tmp"
        final = ckpt_dir / "state.pt"
        torch.save(state, tmp)
        os.replace(tmp, final)

    atomic_write_bytes(ckpt_dir / "meta.json", meta.to_json().encode())
    return ckpt_dir


def is_valid_checkpoint(ckpt_dir: str | Path) -> bool:
    ckpt_dir = Path(ckpt_dir)
    if not (ckpt_dir / "meta.json").is_file():
        return False
    try:
        CheckpointMeta.from_json((ckpt_dir / "meta.json").read_text())
        return True
    except Exception:
        return False


def _atomic_link_or_copy(src: Path, dst: Path) -> None:
    """Publish a file atomically, preferring a same-filesystem hard link."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        tmp.unlink(missing_ok=True)
        try:
            os.link(src, tmp)
        except OSError:
            import shutil
            shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def publish_flat_checkpoint(ckpt_dir: str | Path, output_root: str | Path) -> Path:
    """Mirror one committed checkpoint as flat Kaggle-output-friendly files.

    Kaggle's output downloader has not returned nested checkpoint directories
    reliably. Flat, step-stamped files let the next session restore the newest
    committed state even when only root-level outputs are collected.
    """
    ckpt_dir, output_root = Path(ckpt_dir), Path(output_root)
    if not is_valid_checkpoint(ckpt_dir) or not (ckpt_dir / "state.pt").is_file():
        raise ValueError(f"cannot publish incomplete checkpoint: {ckpt_dir}")
    meta = CheckpointMeta.from_json((ckpt_dir / "meta.json").read_text())
    stem = f"troc-ckpt-{meta.step:09d}"
    output_root.mkdir(parents=True, exist_ok=True)
    # State first, meta second: the meta remains the commit marker.
    _atomic_link_or_copy(ckpt_dir / "state.pt", output_root / f"{stem}.state.pt")
    _atomic_link_or_copy(ckpt_dir / "meta.json", output_root / f"{stem}.meta.json")
    # Keep just the newest flat checkpoint pair; nested checkpoints retain
    # their independent two-generation recovery history.
    for old in output_root.glob("troc-ckpt-*.meta.json"):
        if old.name != f"{stem}.meta.json":
            old_step = old.name.removeprefix("troc-ckpt-").removesuffix(".meta.json")
            (output_root / f"troc-ckpt-{old_step}.state.pt").unlink(missing_ok=True)
            old.unlink(missing_ok=True)
    return output_root / f"{stem}.meta.json"


def restore_flat_checkpoints(output_root: str | Path, ckpt_root: str | Path) -> list[int]:
    """Materialize flat downloaded checkpoint pairs into normal checkpoint dirs."""
    output_root, ckpt_root = Path(output_root), Path(ckpt_root)
    restored: list[int] = []
    for meta_path in sorted(output_root.glob("troc-ckpt-*.meta.json")):
        try:
            meta = CheckpointMeta.from_json(meta_path.read_text())
            stem = f"troc-ckpt-{meta.step:09d}"
            state_path = output_root / f"{stem}.state.pt"
            if not state_path.is_file():
                continue
            target = ckpt_root / f"ckpt-{meta.step:07d}"
            if is_valid_checkpoint(target):
                restored.append(meta.step)
                continue
            target.mkdir(parents=True, exist_ok=True)
            _atomic_link_or_copy(state_path, target / "state.pt")
            _atomic_link_or_copy(meta_path, target / "meta.json")
            if is_valid_checkpoint(target):
                restored.append(meta.step)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return sorted(set(restored))


def recover(ckpt_root: str | Path) -> tuple[Path, CheckpointMeta] | None:
    """Latest *committed* checkpoint under root; ignores stale .tmp files and
    half-written dirs (crash before meta.json)."""
    root = Path(ckpt_root)
    if not root.is_dir():
        return None
    best: tuple[Path, CheckpointMeta] | None = None
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not is_valid_checkpoint(child):
            continue
        meta = CheckpointMeta.from_json((child / "meta.json").read_text())
        if best is None or meta.step > best[1].step:
            best = (child, meta)
    return best


def load_state(ckpt_dir: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    import torch

    return torch.load(Path(ckpt_dir) / "state.pt", map_location=map_location, weights_only=False)


def sweep_stale_tmp(ckpt_root: str | Path) -> int:
    """Remove leftover *.tmp files from killed sessions. Returns count."""
    n = 0
    root = Path(ckpt_root)
    if root.is_dir():
        for tmp in root.rglob("*.tmp"):
            try:
                tmp.unlink()
                n += 1
            except OSError:
                pass
    return n


# --------------------------------------------------------------------------- #
# metric heartbeat (teacher reads partial runs)
# --------------------------------------------------------------------------- #
def write_heartbeat(path: str | Path, payload: dict[str, Any]) -> None:
    payload = dict(payload)
    payload.setdefault("ts", time.time())
    atomic_write_json(path, payload)


def read_heartbeat(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return read_json(p)
    except Exception:
        return None
