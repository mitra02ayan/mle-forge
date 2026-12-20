"""Rescales alpha each step but stays in probability space, which overflows on large transitions."""

import torch


def crf_nll(emissions, transitions, start, end, tags, mask):
    B, T, S = emissions.shape
    rows = torch.arange(B)
    tags = tags.where(mask, 0)
    first = start + emissions[:, 0]
    top = first.max(1, keepdim=True).values
    alpha, log_z = (first - top).exp(), top.squeeze(1)
    score = start[tags[:, 0]] + emissions[rows, 0, tags[:, 0]]
    for t in range(1, T):
        peak = emissions[:, t].max(1, keepdim=True).values
        step = (alpha @ transitions.exp()) * (emissions[:, t] - peak).exp()
        norm = step.sum(1, keepdim=True)
        alpha = torch.where(mask[:, t, None], step / norm, alpha)
        log_z = log_z + (norm.log() + peak).squeeze(1) * mask[:, t]
        gain = transitions[tags[:, t - 1], tags[:, t]] + emissions[rows, t, tags[:, t]]
        score = score + gain * mask[:, t]
    last = tags[rows, mask.sum(1) - 1]
    log_z = log_z + (alpha @ end.exp()).log()
    return (log_z - score - end[last]).mean()
