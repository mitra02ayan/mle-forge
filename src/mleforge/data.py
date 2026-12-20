"""Synthetic corpus with a known entropy floor.

Tokens come from a sparse order-2 Markov chain. Because the generating
probabilities are known, the best achievable validation loss is known too, so a
training run can be graded against truth instead of "the loss went down".
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Corpus:
    train: np.ndarray  # [chains, length]
    val: np.ndarray
    probs: np.ndarray  # [V, V, V]: P(next | prev2, prev1)

    @property
    def vocab(self) -> int:
        return self.probs.shape[0]

    def floor(self) -> float:
        """Mean true NLL (nats) of validation tokens under the generating chain."""
        a, b, c = self.val[:, :-2], self.val[:, 1:-1], self.val[:, 2:]
        return float(-np.log(self.probs[a, b, c]).mean())

    def bigram_loss(self) -> float:
        """Validation NLL of a smoothed bigram model fitted on the train split."""
        counts = np.full((self.vocab, self.vocab), 0.1)
        np.add.at(counts, (self.train[:, :-1].ravel(), self.train[:, 1:].ravel()), 1)
        table = counts / counts.sum(1, keepdims=True)
        return float(-np.log(table[self.val[:, 1:-1], self.val[:, 2:]]).mean())


def make_corpus(
    vocab: int = 32,
    branching: int = 6,
    train_chains: int = 4096,
    val_chains: int = 128,
    length: int = 1024,
    seed: int = 0,
) -> Corpus:
    rng = np.random.default_rng(seed)
    probs = np.zeros((vocab, vocab, vocab))
    for a in range(vocab):
        for b in range(vocab):
            nxt = rng.choice(vocab, size=branching, replace=False)
            probs[a, b, nxt] = rng.dirichlet(np.full(branching, 0.5)) + 1e-3
    probs /= probs.sum(-1, keepdims=True)
    cdf = probs.cumsum(-1)

    n = train_chains + val_chains
    out = np.zeros((n, length), dtype=np.int64)
    out[:, :2] = rng.integers(0, vocab, size=(n, 2))
    for t in range(2, length):
        u = rng.random((n, 1)) * cdf[out[:, t - 2], out[:, t - 1], -1:]
        out[:, t] = (u >= cdf[out[:, t - 2], out[:, t - 1]]).sum(-1)
    return Corpus(out[:train_chains], out[train_chains:], probs)


def batch_at(data: np.ndarray, step: int, batch: int, ctx: int, seed: int) -> torch.Tensor:
    """Batch for a given step. Stateless, so resuming needs no sampler state."""
    rng = np.random.default_rng((seed, step))
    rows = rng.integers(0, data.shape[0], size=batch)
    cols = rng.integers(0, data.shape[1] - ctx, size=batch)
    return torch.from_numpy(data[rows[:, None], cols[:, None] + np.arange(ctx + 1)])
