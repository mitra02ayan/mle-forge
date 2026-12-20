"""Reproducible trainer: token-weighted gradient accumulation and bit-exact resume."""

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import Corpus, batch_at
from .model import LM, Config


@dataclass
class TrainConfig:
    steps: int = 2500
    batch: int = 32
    micro: int = 1
    lr: float = 3e-3
    warmup: int = 100
    weight_decay: float = 0.01
    clip: float = 1.0
    seed: int = 0


class Trainer:
    def __init__(self, model_cfg: Config, cfg: TrainConfig, corpus: Corpus):
        if cfg.batch % cfg.micro:
            raise ValueError("batch must be divisible by micro")
        torch.manual_seed(cfg.seed)
        self.cfg, self.corpus, self.step = cfg, corpus, 0
        self.model = LM(model_cfg)
        decay = [p for p in self.model.parameters() if p.dim() > 1]
        plain = [p for p in self.model.parameters() if p.dim() <= 1]
        self.opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": cfg.weight_decay},
             {"params": plain, "weight_decay": 0.0}],
            lr=cfg.lr, betas=(0.9, 0.98),
        )  # fmt: skip

    def lr_at(self, step: int) -> float:
        c = self.cfg
        if step < c.warmup:
            return c.lr * (step + 1) / c.warmup
        t = (step - c.warmup) / max(1, c.steps - c.warmup)
        return c.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))

    def train_step(self) -> float:
        c = self.cfg
        self.model.train()
        ctx = self.model.cfg.max_len
        tokens = batch_at(self.corpus.train, self.step, c.batch, ctx, c.seed)
        for group in self.opt.param_groups:
            group["lr"] = self.lr_at(self.step)
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for part in tokens.chunk(c.micro):
            logits = self.model(part[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), part[:, 1:].flatten(), reduction="sum")
            loss = loss / (tokens.shape[0] * ctx)
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), c.clip)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"non-finite gradient norm at step {self.step}")
        self.opt.step()
        self.step += 1
        return total

    @torch.no_grad()
    def evaluate(self) -> float:
        """Validation NLL on the same targets used by Corpus.floor (2+ tokens of context)."""
        self.model.eval()
        ctx, total, n = self.model.cfg.max_len, 0.0, 0
        val = torch.from_numpy(self.corpus.val)
        for s in range(0, val.shape[1] - ctx, ctx - 1):
            chunk = val[:, s : s + ctx + 1]
            logits = self.model(chunk[:, :-1])[:, 1:]
            target = chunk[:, 2:]
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="sum")
            total, n = total + loss.item(), n + target.numel()
        return total / n

    def save(self, path: str | Path) -> None:
        """Write atomically, so a crash mid-save never corrupts the last good checkpoint."""
        tmp = f"{path}.tmp"
        torch.save(
            {
                "model": self.model.state_dict(),
                "opt": self.opt.state_dict(),
                "rng": torch.get_rng_state(),
                "step": self.step,
                "model_cfg": self.model.cfg.to_dict(),
                "train_cfg": asdict(self.cfg),
            },
            tmp,
        )
        os.replace(tmp, path)

    def load(self, path: str | Path) -> None:
        s = torch.load(path, weights_only=True)
        if s["train_cfg"] != asdict(self.cfg) or s["model_cfg"] != self.model.cfg.to_dict():
            raise ValueError("checkpoint was written with a different config")
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["opt"])
        self.step = s["step"]
        torch.set_rng_state(s["rng"])


def load_model(path: str | Path) -> LM:
    s = torch.load(path, weights_only=True)
    model = LM(Config(**s["model_cfg"]))
    model.load_state_dict(s["model"])
    return model.eval()
