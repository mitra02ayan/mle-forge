import torch

from mleforge.harness.probes import LargestTensor

B, D, H = 2, 32, 4


def setup(seed, n):
    g = torch.Generator().manual_seed(seed)
    w = {k: torch.randn(D, D, generator=g, dtype=torch.float64) / D**0.5 for k in "qkvo"}
    return torch.randn(B, n, D, generator=g, dtype=torch.float64), w


def oracle(x, w):
    """Loop-based attention written independently of the vectorized reference."""
    d, half = D // H, D // H // 2
    T = x.shape[1]
    freq = 10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)

    def turn(vec, pos):
        c, s = torch.cos(pos * freq), torch.sin(pos * freq)
        a, b = vec[:, :half], vec[:, half:]
        return torch.cat((a * c - b * s, a * s + b * c), -1)

    heads = []
    for h in range(H):
        cols = slice(h * d, (h + 1) * d)
        q, k, v = ((x @ w[n])[..., cols] for n in "qkv")
        ks = torch.stack([turn(k[:, t], t) for t in range(T)], 1)
        rows = []
        for t in range(T):
            s = (ks[:, : t + 1] * turn(q[:, t], t)[:, None]).sum(-1) / d**0.5
            rows.append((s.softmax(-1)[..., None] * v[:, : t + 1]).sum(1))
        heads.append(torch.stack(rows, 1))
    return torch.cat(heads, -1) @ w["o"]


def run(sol, x, w, sizes):
    cache, out, i = None, [], 0
    for n in sizes:
        y, cache = sol.attend(x[:, i : i + n], w, H, cache)
        out.append(y)
        i += n
    return torch.cat(out, 1), cache


def same(a, b):
    assert a.shape == b.shape, f"shape {tuple(a.shape)} != {tuple(b.shape)}"
    err = (a - b).abs().max().item()
    assert err < 1e-9, f"max error {err:.2e}"


def check_full_sequence(sol, seed):
    x, w = setup(seed, 12)
    same(run(sol, x, w, [12])[0], oracle(x, w))


def check_token_by_token(sol, seed):
    x, w = setup(seed, 12)
    same(run(sol, x, w, [1] * 12)[0], oracle(x, w))


def check_uneven_chunks(sol, seed):
    x, w = setup(seed, 14)
    same(run(sol, x, w, [3, 1, 5, 4, 1])[0], oracle(x, w))


def check_step_cost(sol, seed):
    n = 256
    x, w = setup(seed, n)
    _, cache = run(sol, x[:, :-1], w, [n - 1])
    with LargestTensor() as probe:
        sol.attend(x[:, -1:], w, H, cache)
    limit = 2 * B * n * D
    assert probe.peak <= limit, f"{probe.op} allocated {probe.peak} elements, limit {limit}"


def check_cache_is_reusable(sol, seed):
    x, w = setup(seed, 10)
    other, _ = setup(seed + 100, 4)
    _, cache = run(sol, x[:, :6], w, [6])
    first, _ = sol.attend(x[:, 6:], w, H, cache)
    second, _ = sol.attend(other, w, H, cache)
    same(first, oracle(x, w)[:, 6:])
    same(second, oracle(torch.cat((x[:, :6], other), 1), w)[:, 6:])
