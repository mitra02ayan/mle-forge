"""Skips the final partial chunk."""

import torch


def topk(queries, keys, k, max_elements):
    Q, N = queries.shape[0], keys.shape[0]
    chunk = max_elements // Q - k  # room for the running best next to each new chunk
    best = queries.new_empty((Q, 0))
    index = torch.empty((Q, 0), dtype=torch.long)
    for start in range(0, max(1, N - chunk + 1), chunk):
        part = keys[start : start + chunk]
        ids = torch.arange(start, start + part.shape[0]).expand(Q, -1)
        scores = torch.cat((best, queries @ part.T), 1)
        ids = torch.cat((index, ids), 1)
        # Candidates are already in index order within equal scores, so a stable sort keeps it.
        order = scores.sort(dim=1, descending=True, stable=True).indices[:, :k]
        best, index = scores.gather(1, order), ids.gather(1, order)
    return best, index
