import itertools

import torch


def batch(seed, B=5, T=5, S=3, scale=1.0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=g, dtype=dtype)

    lengths = torch.randint(1, T + 1, (B,), generator=g)
    lengths[0], lengths[1] = T, 1
    mask = torch.arange(T)[None] < lengths[:, None]
    tags = torch.randint(0, S, (B, T), generator=g).where(mask, -100)
    return [rnd(B, T, S) * scale, rnd(S, S) * scale, rnd(S) * scale, rnd(S) * scale, tags, mask]


def oracle(em, tr, start, end, tags, mask):
    """Enumerate every tag path."""
    losses = []
    for b in range(em.shape[0]):
        n = int(mask[b].sum())

        def score(path, b=b, n=n):
            s = start[path[0]] + end[path[-1]] + sum(em[b, t, path[t]] for t in range(n))
            return s + sum(tr[path[t - 1], path[t]] for t in range(1, n))

        paths = itertools.product(range(em.shape[2]), repeat=n)
        log_z = torch.stack([score(p) for p in paths]).logsumexp(0)
        losses.append(log_z - score(tags[b, :n].tolist()))
    return torch.stack(losses).mean()


def check_matches_enumeration(sol, seed):
    args = batch(seed)
    got, want = sol.crf_nll(*args), oracle(*args)
    assert torch.isclose(got, want, rtol=1e-9), f"loss {got.item()} != {want.item()}"


def check_gradients_match(sol, seed):
    args = batch(seed)
    leaves = [a.requires_grad_() for a in args[:4]]
    got = torch.autograd.grad(sol.crf_nll(*args), leaves)
    want = torch.autograd.grad(oracle(*args), leaves)
    for name, g, w in zip(("emissions", "transitions", "start", "end"), got, want, strict=True):
        assert torch.allclose(g, w, atol=1e-9), f"wrong gradient for {name}"


def check_padding_is_inert(sol, seed):
    args = batch(seed)
    base = sol.crf_nll(*args)
    noisy = args[0].masked_fill(~args[5][..., None], 1e3)
    tags = args[4].where(args[5], 1)
    got = sol.crf_nll(noisy, *args[1:4], tags, args[5])
    assert torch.isclose(base, got, rtol=1e-12), "loss depends on padded positions"


def check_extreme_float32(sol, seed):
    args = batch(seed, B=4, T=60, S=8, scale=1e4, dtype=torch.float32)
    leaves = [a.requires_grad_() for a in args[:4]]
    loss = sol.crf_nll(*args)
    assert torch.isfinite(loss), f"loss is {loss.item()}"
    for g in torch.autograd.grad(loss, leaves):
        assert torch.isfinite(g).all(), "non-finite gradient"
    wide = [a.detach().double() for a in args[:4]]
    exact = sol.crf_nll(*wide, *args[4:])
    assert torch.isclose(loss.double(), exact, rtol=1e-3), "float32 and float64 disagree"


def check_large_but_exact(sol, seed):
    args = batch(seed, T=4, scale=300.0)
    got, want = sol.crf_nll(*args), oracle(*args)
    assert torch.isclose(got, want, rtol=1e-9), f"loss {got.item()} != {want.item()}"
