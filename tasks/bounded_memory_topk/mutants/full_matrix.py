"""Exact, but materializes the full score matrix."""

import torch


def topk(queries, keys, k, max_elements):
    scores, index = (queries @ keys.T).sort(dim=1, descending=True, stable=True)
    return scores[:, :k], index[:, :k].to(torch.long)
