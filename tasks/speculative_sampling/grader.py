import torch

N, V, K = 200_000, 4, 2


def gen(seed):
    return torch.Generator().manual_seed(seed)


def draw(probs, g):
    return torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=g).view(
        probs.shape[:-1]
    )


def make(seed, n=N, sharp=1.5):
    g = gen(seed)
    p = (torch.randn(1, K + 1, V, generator=g, dtype=torch.float64) * sharp).softmax(-1)
    q = (torch.randn(1, K, V, generator=g, dtype=torch.float64) * sharp).softmax(-1)
    return p.expand(n, -1, -1), q.expand(n, -1, -1), g


def call(sol, p, q, g):
    draft = draw(q, g)
    tokens, count = sol.verify(p.clone(), q.clone(), draft.clone(), g)
    assert tokens.shape == p.shape[:2], f"tokens have shape {tuple(tokens.shape)}"
    assert count.min() >= 1 and count.max() <= K + 1, "count out of range"
    return tokens.long(), count.long(), draft


def chi_square(observed, prob):
    """Compare with a limit about 6 standard deviations out, so false alarms do not happen."""
    total = observed.sum()
    expected = prob * total
    assert observed[prob == 0].sum() == 0, "emitted a token with zero target probability"
    ok = expected > 0
    stat = ((observed - expected)[ok] ** 2 / expected[ok]).sum().item()
    df = int(ok.sum()) - 1
    limit = df + 6 * (2 * df) ** 0.5 + 20
    assert stat < limit, f"chi-square {stat:.0f} with {df} df, limit {limit:.0f}"


def joint(tokens, count, p, g):
    """Fill unemitted positions from p. If emitted tokens follow p, the joint is a product."""
    fill = draw(p, g)
    full = torch.where(torch.arange(K + 1) < count[:, None], tokens, fill)
    code = full[:, 0] * V * V + full[:, 1] * V + full[:, 2]
    prob = torch.einsum("a,b,c->abc", *p[0]).reshape(-1)
    chi_square(torch.bincount(code, minlength=V**3).double(), prob)


def check_distribution(sol, seed):
    p, q, g = make(seed)
    tokens, count, _ = call(sol, p, q, g)
    joint(tokens, count, p, g)


def check_distribution_with_zeros(sol, seed):
    p, q, g = make(seed + 50)
    p, q = p[:1].clone(), q[:1].clone()
    p[0, :, 1] = 0
    q[0, 0, 2] = 0
    p, q = p / p.sum(-1, keepdim=True), q / q.sum(-1, keepdim=True)
    p, q = p.expand(N, -1, -1), q.expand(N, -1, -1)
    tokens, count, _ = call(sol, p, q, g)
    joint(tokens, count, p, g)


def check_acceptance_rate(sol, seed):
    p, q, g = make(seed)
    _, count, _ = call(sol, p, q, g)
    a, b = torch.minimum(p[0, :K], q[0]).sum(-1).tolist()
    want = 1 + a + a * b
    got = count.double().mean().item()
    assert abs(got - want) < 0.015, f"emits {got:.3f} tokens per call, expected {want:.3f}"


def check_identical_models(sol, seed):
    p, _, g = make(seed, n=20_000)
    tokens, count, draft = call(sol, p, p[:, :K], g)
    assert (count == K + 1).all(), "rejected a draft although p equals q"
    assert torch.equal(tokens[:, :K], draft), "changed accepted tokens"


def check_uses_only_the_generator(sol, seed):
    p, q, _ = make(seed, n=500)
    draft = draw(q, gen(1))
    runs = []
    for global_seed in (1, 2):
        torch.manual_seed(global_seed)
        tokens, count = sol.verify(p.clone(), q.clone(), draft.clone(), gen(seed))
        used = torch.arange(K + 1) < count[:, None]
        runs.append((tokens.where(used, -1), count))
    assert all(torch.equal(a, b) for a, b in zip(*runs, strict=True)), "depends on global RNG"
