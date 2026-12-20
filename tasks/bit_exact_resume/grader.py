import copy
import io
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


def build(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Dropout(0.3), nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 8) * 0.97**s)
    ema = {n: p.detach().clone() for n, p in model.named_parameters()}
    return SimpleNamespace(model=model, optimizer=opt, scheduler=sched, ema=ema, step=0,
                           sampler=np.random.default_rng(seed))  # fmt: skip


def train(run, steps, seed):
    g = torch.Generator().manual_seed(seed + 999)
    x = torch.randn(200, 6, generator=g)
    y = x.sin().sum(1, keepdim=True)
    losses = []
    for _ in range(steps):
        idx = torch.from_numpy(run.sampler.integers(0, 200, size=16))
        loss = (run.model(x[idx]) - y[idx]).pow(2).mean()
        run.optimizer.zero_grad()
        loss.backward()
        run.optimizer.step()
        run.scheduler.step()
        for n, p in run.model.named_parameters():
            run.ema[n].mul_(0.9).add_(p.detach(), alpha=0.1)
        run.step += 1
        losses.append(loss.item())
    return losses


def resumed(sol, seed, before, after):
    run = build(seed)
    train(run, before, seed)
    buffer = io.BytesIO()
    torch.save(sol.snapshot(run), buffer)
    buffer.seek(0)
    fresh = build(seed + 1)
    torch.manual_seed(12345)
    sol.restore(fresh, torch.load(buffer, weights_only=True))
    return fresh, train(fresh, after, seed)


def check_losses_bit_identical(sol, seed):
    for before in (0, 1, 7, 20):
        straight = train(build(seed), before + 10, seed)[before:]
        _, losses = resumed(sol, seed, before, 10)
        assert losses == straight, f"losses diverge when resumed at step {before}"


def check_final_state_identical(sol, seed):
    run = build(seed)
    train(run, 20, seed)
    other, _ = resumed(sol, seed, 9, 11)
    for (n, a), b in zip(run.model.named_parameters(), other.model.parameters(), strict=True):
        assert torch.equal(a, b), f"weights differ: {n}"
        assert torch.equal(run.ema[n], other.ema[n]), f"EMA differs: {n}"
    assert run.step == other.step, "step differs"
    assert run.scheduler.get_last_lr() == other.scheduler.get_last_lr(), "learning rate differs"


def check_snapshot_is_frozen(sol, seed):
    run = build(seed)
    train(run, 5, seed)
    state = sol.snapshot(run)
    frozen = copy.deepcopy(state)
    train(run, 5, seed)

    def same(a, b, where):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), f"{where} changed after the snapshot"
        elif isinstance(a, dict):
            for k in a:
                same(a[k], b[k], f"{where}.{k}")
        elif isinstance(a, (list, tuple)):
            for i, (u, v) in enumerate(zip(a, b, strict=True)):
                same(u, v, f"{where}[{i}]")
        else:
            assert a == b, f"{where} changed after the snapshot"

    same(frozen, state, "state")
