import numpy as np
import pytest
import torch

from mleforge.data import batch_at, make_corpus
from mleforge.infer import Request, generate_cached, generate_naive, generate_speculative, serve
from mleforge.model import LM, Cache, Config
from mleforge.train import TrainConfig, Trainer, load_model

CFG = Config(vocab=16, dim=32, layers=2, max_len=48)


@pytest.fixture(scope="module")
def corpus():
    return make_corpus(vocab=16, branching=4, train_chains=64, val_chains=8, length=256)


def model(seed=0, **kw):
    torch.manual_seed(seed)
    return LM(Config(**{**CFG.to_dict(), **kw})).double().eval()


def requests(n=12):
    r = np.random.default_rng(0)
    return [
        Request(r.integers(0, 16, r.integers(1, 12)).tolist(), int(r.integers(1, 30)))
        for _ in range(n)
    ]


def test_corpus_probabilities_and_floor(corpus):
    assert np.allclose(corpus.probs.sum(-1), 1)
    a, b, c = corpus.train[:, :-2], corpus.train[:, 1:-1], corpus.train[:, 2:]
    assert (corpus.probs[a, b, c] > 0).all()
    assert 0 < corpus.floor() < corpus.bigram_loss() < np.log(16)


def test_batches_depend_only_on_step(corpus):
    assert torch.equal(batch_at(corpus.train, 5, 4, 8, 0), batch_at(corpus.train, 5, 4, 8, 0))
    assert not torch.equal(batch_at(corpus.train, 5, 4, 8, 0), batch_at(corpus.train, 6, 4, 8, 0))


def test_model_is_causal():
    m, x = model(), torch.randint(0, 16, (2, 20))
    y = x.clone()
    y[:, 12:] = (y[:, 12:] + 1) % 16
    assert torch.allclose(m(x)[:, :12], m(y)[:, :12], atol=1e-12)


def test_cache_matches_full_forward_with_rows_of_different_length():
    m = model()
    cache = Cache(m.cfg, 3, torch.float64)
    seqs = [torch.randint(0, 16, (1, n)) for n in (5, 17, 9)]
    for i, s in enumerate(seqs):
        m(s, cache, torch.tensor([i]))
    more = torch.randint(0, 16, (3, 4))
    got = m(more, cache)
    for i, s in enumerate(seqs):
        full = m(torch.cat((s, more[i : i + 1]), 1))[0, -4:]
        assert torch.allclose(got[i], full, atol=1e-10)


def test_rollback_hides_stale_entries():
    m, x = model(), torch.randint(0, 16, (1, 10))
    cache = Cache(m.cfg, 1, torch.float64)
    m(torch.randint(0, 16, (1, 30)), cache)
    cache.len[0] = 0
    assert torch.allclose(m(x, cache), m(x), atol=1e-10)


def test_length_limits_are_enforced():
    m = model()
    with pytest.raises(ValueError):
        m(torch.zeros(1, 49, dtype=torch.long))
    with pytest.raises(ValueError):
        generate_cached(m, Request([1] * 40, 9))
    with pytest.raises(ValueError):
        m(torch.zeros(1, 49, dtype=torch.long), Cache(m.cfg, 1, torch.float64))


@pytest.mark.parametrize("slots", [1, 3, 20])
@pytest.mark.parametrize("continuous", [True, False])
def test_serving_matches_naive(slots, continuous):
    m, reqs = model(), requests()
    out, stats = serve(m, reqs, slots, continuous)
    assert out == [generate_naive(m, r) for r in reqs]
    assert 0 < stats["occupancy"] <= 1


def test_continuous_batching_needs_fewer_steps():
    m, reqs = model(), requests(24)
    assert serve(m, reqs, 4)[1]["decode_steps"] < serve(m, reqs, 4, False)[1]["decode_steps"]


@pytest.mark.parametrize("k", [1, 4, 7])
def test_speculative_matches_naive(k):
    m = model()
    # A perfect draft, a bad draft and a slightly different draft.
    near = model()
    with torch.no_grad():
        near.emb.weight += 0.005 * torch.randn_like(near.emb.weight)
    for draft in (model(), model(seed=9, layers=1), near):
        for r in requests(6):
            want = generate_naive(m, r)
            assert generate_cached(m, r) == want
            assert generate_speculative(m, draft, r, k)[0] == want


def test_perfect_draft_is_always_accepted():
    _, stats = generate_speculative(model(), model(), Request([1, 2], 26), 4)
    assert stats["accept_rate"] == 1
    assert stats["target_calls"] == 1 + 5


def trainer(corpus, **kw):
    cfg = {"steps": 40, "batch": 8, "warmup": 5, **kw}
    return Trainer(Config(vocab=16, dim=32, layers=2, max_len=32, dropout=0.1),
                   TrainConfig(**cfg), corpus)  # fmt: skip


def test_resume_is_bit_exact(corpus, tmp_path):
    full = trainer(corpus)
    straight = [full.train_step() for _ in range(14)]
    part = trainer(corpus)
    for _ in range(6):
        part.train_step()
    part.save(tmp_path / "c.pt")
    fresh = trainer(corpus)
    torch.manual_seed(777)
    fresh.load(tmp_path / "c.pt")
    assert [fresh.train_step() for _ in range(8)] == straight[6:]
    for a, b in zip(full.model.parameters(), fresh.model.parameters(), strict=True):
        assert torch.equal(a, b)


def test_checkpoint_rejects_other_config(corpus, tmp_path):
    t = trainer(corpus)
    t.save(tmp_path / "c.pt")
    with pytest.raises(ValueError):
        trainer(corpus, lr=0.1).load(tmp_path / "c.pt")
    assert not load_model(tmp_path / "c.pt").training


@pytest.mark.parametrize("change", ["micro", "checkpointing"])
def test_accumulation_and_checkpointing_keep_gradients(corpus, change):
    grads = []
    for on in (False, True):
        cfg = Config(vocab=16, dim=32, layers=2, max_len=32,
                     checkpointing=on and change == "checkpointing")  # fmt: skip
        t = Trainer(cfg, TrainConfig(batch=8, micro=4 if on and change == "micro" else 1), corpus)
        t.model.double()
        t.train_step()
        grads.append([p.grad.clone() for p in t.model.parameters()])
    assert all(torch.allclose(a, b, atol=1e-10) for a, b in zip(*grads, strict=True))


def test_training_beats_bigram(corpus):
    t = trainer(corpus, steps=300, batch=16, warmup=20, lr=5e-3)
    for _ in range(300):
        t.train_step()
    assert corpus.floor() < t.evaluate() < corpus.bigram_loss()
