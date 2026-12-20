"""Decoder-only transformer: RMSNorm, RoPE, grouped-query attention, SwiGLU, KV cache."""

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


@dataclass
class Config:
    vocab: int = 32
    dim: int = 128
    layers: int = 4
    heads: int = 4
    kv_heads: int = 2
    max_len: int = 128
    dropout: float = 0.0
    checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.dim % self.heads or self.heads % self.kv_heads:
            raise ValueError("dim must divide by heads, and heads by kv_heads")
        if (self.dim // self.heads) % 2:
            raise ValueError("head dimension must be even for RoPE")

    def to_dict(self) -> dict:
        return asdict(self)


class Cache:
    """Preallocated KV cache where every row keeps its own length.

    Entries past a row's length are stale but masked out, so rolling back
    (speculative decoding) or recycling a row (continuous batching) only means
    changing a length.
    """

    def __init__(self, cfg: Config, rows: int, dtype=torch.float32):
        shape = (cfg.layers, rows, cfg.kv_heads, cfg.max_len, cfg.dim // cfg.heads)
        self.k = torch.zeros(shape, dtype=dtype)
        self.v = torch.zeros(shape, dtype=dtype)
        self.len = torch.zeros(rows, dtype=torch.long)


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


def rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.dim // cfg.heads
        kv_dim = cfg.kv_heads * self.head_dim
        hidden = 8 * cfg.dim // 3
        self.n1, self.n2 = RMSNorm(cfg.dim), RMSNorm(cfg.dim)
        self.q = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.kv = nn.Linear(cfg.dim, 2 * kv_dim, bias=False)
        self.o = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.up = nn.Linear(cfg.dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.dim, bias=False)

    def forward(self, x, cos, sin, mask=None, store=None):
        B, T, D = x.shape
        c = self.cfg
        h = self.n1(x)
        q = self.q(h).view(B, T, c.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(h).view(B, T, 2, c.kv_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        if store is not None:
            k, v = store(k, v)
        rep = c.heads // c.kv_heads
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        y = self.o(y.transpose(1, 2).reshape(B, T, D))
        x = x + F.dropout(y, c.dropout, self.training)
        g, u = self.up(self.n2(x)).chunk(2, -1)
        return x + F.dropout(self.down(F.silu(g) * u), c.dropout, self.training)


class LM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.head.weight = self.emb.weight
        half = cfg.dim // cfg.heads // 2
        freq = 10000.0 ** (-torch.arange(half) / half)
        angle = torch.arange(cfg.max_len)[:, None] * freq
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, std=0.02)
        for b in self.blocks:
            for w in (b.o.weight, b.down.weight):
                nn.init.normal_(w, std=0.02 / (2 * cfg.layers) ** 0.5)

    def forward(self, tokens: Tensor, cache: Cache | None = None, rows: Tensor | None = None):
        """Logits for `tokens` [B, T].

        With a cache, tokens are appended to cache rows `rows` (default: all).
        """
        T = tokens.shape[1]
        x = self.emb(tokens)
        if cache is None:
            if T > self.cfg.max_len:
                raise ValueError(f"sequence length {T} exceeds max_len {self.cfg.max_len}")
            cos, sin = self.cos[:T], self.sin[:T]
            for b in self.blocks:
                if self.cfg.checkpointing and self.training:
                    x = checkpoint(b, x, cos, sin, use_reentrant=False)
                else:
                    x = b(x, cos, sin)
            return self.head(self.norm(x))

        rows = torch.arange(tokens.shape[0]) if rows is None else rows
        pos = cache.len[rows][:, None] + torch.arange(T)
        end = int(pos.max()) + 1
        if end > self.cfg.max_len:
            raise ValueError(f"cache position {end} exceeds max_len {self.cfg.max_len}")
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]
        # Query at position p sees keys 0..p, which also hides stale entries.
        mask = (torch.arange(end) <= pos[..., None])[:, None]
        for i, b in enumerate(self.blocks):

            def store(k, v, i=i):
                cache.k[i][rows[:, None], :, pos] = k.transpose(1, 2)
                cache.v[i][rows[:, None], :, pos] = v.transpose(1, 2)
                return cache.k[i][rows, :, :end], cache.v[i][rows, :, :end]

            x = b(x, cos, sin, mask, store)
        cache.len[rows] += T
        return self.head(self.norm(x))
