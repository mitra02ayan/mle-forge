"""Correct output, but caches inputs and recomputes everything."""

import torch


def rope(x, positions):
    """Rotate x [B, H, T, d] by its absolute positions [T]."""
    half = x.shape[-1] // 2
    freq = 10000.0 ** (-torch.arange(half, dtype=x.dtype) / half)
    angle = positions.to(x.dtype)[:, None] * freq
    a, b = x[..., :half], x[..., half:]
    cos, sin = angle.cos(), angle.sin()
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)


def full(x, w, n_heads, cache=None):
    B, T, D = x.shape
    start = 0 if cache is None else cache[0].shape[2]
    positions = torch.arange(start, start + T)

    def split(name):
        return (x @ w[name]).view(B, T, n_heads, D // n_heads).transpose(1, 2)

    q, k, v = rope(split("q"), positions), rope(split("k"), positions), split("v")
    if cache is not None:
        k = torch.cat((cache[0], k), 2)
        v = torch.cat((cache[1], v), 2)
    scores = q @ k.transpose(-1, -2) / (D // n_heads) ** 0.5
    visible = torch.arange(start + T)[None] <= positions[:, None]
    scores = scores.masked_fill(~visible, float("-inf"))
    y = scores.softmax(-1) @ v
    return y.transpose(1, 2).reshape(B, T, D) @ w["o"], (k, v)


def attend(x, w, n_heads, cache=None):
    seen = x if cache is None else torch.cat((cache, x), 1)
    y, _ = full(seen, w, n_heads)
    return y[:, -x.shape[1] :], seen
