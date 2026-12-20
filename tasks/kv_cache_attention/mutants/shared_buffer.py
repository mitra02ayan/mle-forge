"""Appends to the cache in place, so two continuations corrupt each other."""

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
    cache = {"k": [], "v": [], "n": 0} if cache is None else cache
    start = cache["n"]
    positions = torch.arange(start, start + T)

    def split(name):
        return (x @ w[name]).view(B, T, n_heads, D // n_heads).transpose(1, 2)

    q = rope(split("q"), positions)
    cache["k"].append(rope(split("k"), positions))
    cache["v"].append(split("v"))
    cache["n"] += T
    k, v = torch.cat(cache["k"], 2), torch.cat(cache["v"], 2)
    scores = q @ k.transpose(-1, -2) / (D // n_heads) ** 0.5
    visible = torch.arange(start + T)[None] <= positions[:, None]
    scores = scores.masked_fill(~visible, float("-inf"))
    y = scores.softmax(-1) @ v
    return y.transpose(1, 2).reshape(B, T, D) @ w["o"], cache
