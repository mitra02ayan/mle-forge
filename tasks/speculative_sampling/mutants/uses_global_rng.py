"""Draws the uniforms from the global RNG, so runs are not reproducible."""

import torch


def verify(p, q, draft, generator):
    N, K = draft.shape
    rows = torch.arange(N)
    p_tok = p[:, :K].gather(-1, draft[..., None]).squeeze(-1)
    q_tok = q.gather(-1, draft[..., None]).squeeze(-1)
    # Accept with probability min(1, p / q), written without dividing by q.
    u = torch.rand(N, K, dtype=p.dtype)
    accepted = (u * q_tok < p_tok).long().cumprod(1).sum(1)

    # Rejected rows sample from the leftover mass max(p - q, 0); full rows sample from p.
    padded = torch.cat((q, torch.zeros_like(p[:, :1])), 1)
    target = p[rows, accepted]
    residual = (target - padded[rows, accepted]).clamp(min=0)
    empty = residual.sum(-1, keepdim=True) <= 0
    residual = torch.where(empty, target, residual)
    extra = torch.multinomial(residual, 1, generator=generator).squeeze(1)

    tokens = torch.cat((draft, draft[:, :1]), 1)
    tokens[rows, accepted] = extra
    return tokens, accepted + 1
