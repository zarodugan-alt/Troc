"""Near-duplicate detection: word shingles + MinHash + LSH banding.

Deterministic (fixed seeds) so the same corpus always dedups identically —
required for reproducible shard manifests (ARCH §13-C1: dedup BEFORE split).
"""

from __future__ import annotations

import hashlib
import random
from itertools import combinations

_SEED = 20261215  # fixed golden seed — dedup must be deterministic


def shingle(text: str, k: int = 5) -> set[str]:
    words = text.lower().split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _hash01(item: str, seed: int) -> int:
    b = f"{seed}:{item}".encode()
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "big")


def minhash_sig(shingles: set[str], num_perm: int = 64) -> tuple[int, ...]:
    if not shingles:
        return tuple(0 for _ in range(num_perm))
    sig = []
    for p in range(num_perm):
        seed = _SEED + p * 1000003
        sig.append(min(_hash01(s, seed) for s in shingles))
    return tuple(sig)


def jaccard_est(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(x == y for x, y in zip(a, b)) / len(a)


def _band_buckets(sigs: list[tuple[int, ...]], rows: int = 8) -> dict[tuple, list[int]]:
    """LSH: b = num_perm/rows bands; equal band → candidate pair."""
    buckets: dict[tuple, list[int]] = {}
    num_perm = len(sigs[0]) if sigs else 0
    for idx, sig in enumerate(sigs):
        for start in range(0, num_perm, rows):
            band = sig[start:start + rows]
            if len(band) < rows:
                continue
            buckets.setdefault(band, []).append(idx)
    return buckets


def near_dup_groups(texts: list[str], threshold: float = 0.8, k: int = 5,
                    num_perm: int = 64) -> list[list[int]]:
    """Union-find over LSH candidate pairs; returns groups of dup indices.

    Guarantees: identical texts always share a group; unrelated texts (Jaccard
    well below threshold) never do. Near-threshold pairs use exact MinHash
    Jaccard as the final judge.
    """
    sigs = [minhash_sig(shingle(t, k), num_perm) for t in texts]
    parent = list(range(len(texts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for _, idxs in _band_buckets(sigs).items():
        for i, j in combinations(sorted(set(idxs)), 2):
            if jaccard_est(sigs[i], sigs[j]) >= threshold:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(len(texts)):
        groups.setdefault(find(i), []).append(i)
    return [g for g in groups.values() if len(g) > 1] or []
