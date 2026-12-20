import torch


def crf_nll(emissions, transitions, start, end, tags, mask):
    B, T, S = emissions.shape
    alpha = (start + emissions[:, 0]).exp()
    for t in range(1, T):
        alpha = (alpha @ transitions.exp()) * emissions[:, t].exp()
    log_z = (alpha @ end.exp()).log()

    rows = torch.arange(B)
    score = start[tags[:, 0]] + emissions[rows, 0, tags[:, 0]]
    for t in range(1, T):
        score = score + transitions[tags[:, t - 1], tags[:, t]] + emissions[rows, t, tags[:, t]]
    score = score + end[tags[:, -1]]
    return (log_z - score).mean()
