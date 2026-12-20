import copy

import torch
import torch.nn.functional as F
from torch import nn

V, T = 11, 6


def setup(seed, empty=False):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Embedding(V, 8), nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, V))
    model.double()
    g = torch.Generator().manual_seed(seed)
    batches = []
    for b, keep in ((2, 0.9), (5, 0.15), (3, 0.5)):
        x = torch.randint(0, V, (b, T), generator=g)
        y = torch.randint(0, V, (b, T), generator=g)
        y[torch.rand(b, T, generator=g) > keep] = -100
        y[0, 0] = 1
        batches.append((x, y))
    if empty:
        x = torch.randint(0, V, (2, T), generator=g)
        batches.insert(1, (x, torch.full((2, T), -100)))
    return model, batches


def oracle(model, batches, max_norm):
    """One full-batch step with clipping written out by hand. SGD exposes gradient scale."""
    model = copy.deepcopy(model)
    x, y = (torch.cat(z) for z in zip(*batches, strict=True))
    logp = F.log_softmax(model(x), -1)[y != -100]
    loss = -logp[torch.arange(len(logp)), y[y != -100]].mean()
    grads = torch.autograd.grad(loss, list(model.parameters()))
    norm = torch.sqrt(sum((g**2).sum() for g in grads))
    scale = min(1.0, max_norm / norm.item())
    with torch.no_grad():
        for p, g in zip(model.parameters(), grads, strict=True):
            p -= 0.5 * scale * g
    return model, loss.item(), norm.item()


def compare(sol, seed, max_norm=1e9, empty=False, stale=False):
    model, batches = setup(seed, empty)
    if max_norm == "tight":
        max_norm = 0.3 * oracle(model, batches, 1e9)[2]
    want, loss, _ = oracle(model, batches, max_norm)
    if stale:
        for p in model.parameters():
            p.grad = torch.ones_like(p)
    got = sol.train_step(model, torch.optim.SGD(model.parameters(), lr=0.5), batches, max_norm)
    assert abs(got - loss) < 1e-9, f"loss {got} != {loss}"
    for (n, a), b in zip(model.named_parameters(), want.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6, rtol=0), f"wrong update for {n}"


def check_uneven_label_counts(sol, seed):
    compare(sol, seed)


def check_clipping(sol, seed):
    compare(sol, seed, max_norm="tight")


def check_empty_micro_batch(sol, seed):
    compare(sol, seed, empty=True)


def check_stale_gradients(sol, seed):
    compare(sol, seed, stale=True)


def check_micro_batches_stay_separate(sol, seed):
    model, batches = setup(seed)
    sizes = []
    model.register_forward_pre_hook(lambda m, args: sizes.append(args[0].shape[0]))
    sol.train_step(model, torch.optim.SGD(model.parameters(), lr=0.1), batches, 1.0)
    assert sizes and max(sizes) <= 5, f"ran the model on batches of {sizes}"
