import torch


def topk(queries, keys, k, max_elements):
    scores = queries @ keys.T
    return torch.topk(scores, k, dim=1)
