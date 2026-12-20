"""Skips the causal mask whenever a cache exists, which leaks inside multi-token chunks."""

import torch


def rope(x, positions):
    """Rotate x [B, H, T, d] by its absolute positions [T]."""
    half = x.shape[-1] // 2
    freq = 10000.0 ** (-torch.arange(half, dtype=x.dtype) / half)
    angle = positions.to(x.dtype)[:, None] * freq
    a, b = x[..., :half], x[..., half:]
    cos, sin = angle.cos(), angle.sin()
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)


def attend(x, w, n_heads, cache=None):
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
    if cache is None:
        scores = scores.masked_fill(~visible, float("-inf"))
    y = scores.softmax(-1) @ v
    return y.transpose(1, 2).reshape(B, T, D) @ w["o"], (k, v)
