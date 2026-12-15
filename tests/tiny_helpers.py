"""Shared test helpers (kept importable without torch at module import time)."""

import torch


def make_batch(b: int, t: int, vocab: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    # ids in [RESERVED, vocab) so batches look like real subword data
    ids = torch.randint(512, vocab, (b, t), generator=g)
    return ids, ids.clone()
