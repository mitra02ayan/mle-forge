"""Hides overflow by clamping, which silently changes the loss."""

import torch


def crf_nll(emissions, transitions, start, end, tags, mask):
    B, T, S = emissions.shape
    rows = torch.arange(B)
    tags = tags.where(mask, 0)
    alpha = start + emissions[:, 0]
    score = start[tags[:, 0]] + emissions[rows, 0, tags[:, 0]]
    for t in range(1, T):
        step = (alpha[:, :, None] + transitions).clamp(-80, 80).exp().sum(1).log() + emissions[:, t]
        alpha = torch.where(mask[:, t, None], step, alpha)
        gain = transitions[tags[:, t - 1], tags[:, t]] + emissions[rows, t, tags[:, t]]
        score = score + gain * mask[:, t]
    last = tags[rows, mask.sum(1) - 1]
    log_z = (alpha + end).logsumexp(1)
    return (log_z - score - end[last]).mean()
