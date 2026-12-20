"""Samples from p directly: right distribution, no speed-up."""

import torch


def verify(p, q, draft, generator):
    N, K = draft.shape
    tokens = torch.zeros(N, K + 1, dtype=torch.long)
    tokens[:, 0] = torch.multinomial(p[:, 0], 1, generator=generator).squeeze(1)
    return tokens, torch.ones(N, dtype=torch.long)
