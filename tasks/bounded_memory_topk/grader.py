import torch

from mleforge.harness.probes import LargestTensor


def expected(q, keys, k):
    """Sort in plain Python by (-score, index)."""
    rows = [[sum(a * b for a, b in zip(u, v, strict=True)) for v in keys.tolist()]
            for u in q.tolist()]  # fmt: skip
    ids = [sorted(range(len(r)), key=lambda i, r=r: (-r[i], i))[:k] for r in rows]
    return (
        torch.tensor([[r[i] for i in ix] for r, ix in zip(rows, ids, strict=True)]),
        torch.tensor(ids),
    )


def data(seed, q, n, d=8, levels=1000):
    """Small integers in float32, so scores are exact and equality is meaningful."""
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randint(-levels, levels + 1, (q, d), generator=g).float(),
        torch.randint(-1, 2, (n, d), generator=g).float(),
    )


def compare(sol, q, keys, k, budget):
    s, i = sol.topk(q, keys, k, budget)
    es, ei = expected(q, keys, k)
    assert s.shape == es.shape, f"scores have shape {tuple(s.shape)}"
    assert torch.equal(s.double(), es.double()), "wrong scores"
    assert torch.equal(i.long(), ei), "wrong indices"


def check_exact(sol, seed):
    q, keys = data(seed, 6, 500)
    compare(sol, q, keys, 10, 4 * 6 * 10)


def check_ties_prefer_low_index(sol, seed):
    q, keys = data(seed, 5, 300, d=3, levels=1)
    compare(sol, q, keys, 20, 4 * 5 * 20)


def check_best_match_at_the_end(sol, seed):
    q, keys = data(seed, 3, 101)
    keys[-1] = q[0].sign() * 5
    compare(sol, q, keys, 4, 48)


def check_k_equals_n(sol, seed):
    q, keys = data(seed, 4, 17)
    compare(sol, q, keys, 17, 4 * 4 * 17)


def check_memory_budget(sol, seed):
    q, keys = data(seed, 64, 20_000)
    for k, budget in ((10, 4 * 64 * 10), (50, 100_000)):
        with LargestTensor() as probe:
            sol.topk(q, keys, k, budget)
        assert probe.peak <= budget, f"{probe.op} allocated {probe.peak}, budget {budget}"
