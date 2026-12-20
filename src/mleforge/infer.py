"""Greedy decoding four ways. All must emit the same tokens; only the cost differs."""

from collections import deque
from dataclasses import dataclass

import torch

from .model import LM, Cache


@dataclass
class Request:
    prompt: list[int]
    max_new: int


def _check(model: LM, reqs: list[Request]) -> None:
    for r in reqs:
        if not r.prompt or r.max_new < 1:
            raise ValueError("requests need a non-empty prompt and max_new >= 1")
        if len(r.prompt) + r.max_new > model.cfg.max_len:
            raise ValueError("prompt + max_new exceeds max_len")


@torch.inference_mode()
def generate_naive(model: LM, r: Request) -> list[int]:
    """Recompute the whole sequence for every token."""
    _check(model, [r])
    seq = list(r.prompt)
    for _ in range(r.max_new):
        seq.append(int(model(torch.tensor([seq]))[0, -1].argmax()))
    return seq[len(r.prompt) :]


@torch.inference_mode()
def generate_cached(model: LM, r: Request) -> list[int]:
    _check(model, [r])
    cache = Cache(model.cfg, 1, model.emb.weight.dtype)
    tok = int(model(torch.tensor([r.prompt]), cache)[0, -1].argmax())
    out = [tok]
    while len(out) < r.max_new:
        tok = int(model(torch.tensor([[tok]]), cache)[0, -1].argmax())
        out.append(tok)
    return out


@torch.inference_mode()
def serve(
    model: LM, reqs: list[Request], slots: int, continuous: bool = True
) -> tuple[list[list[int]], dict]:
    """Batched serving.

    continuous=True refills a slot as soon as its request finishes.
    continuous=False waits for the whole batch (static batching baseline).
    """
    _check(model, reqs)
    cache = Cache(model.cfg, slots, model.emb.weight.dtype)
    queue, out = deque(range(len(reqs))), [[] for _ in reqs]
    active: dict[int, int] = {}  # slot -> request id
    steps = used = 0
    while queue or active:
        if continuous or not active:
            for s in range(slots):
                while s not in active and queue:
                    i = queue.popleft()
                    cache.len[s] = 0
                    logits = model(torch.tensor([reqs[i].prompt]), cache, torch.tensor([s]))
                    out[i].append(int(logits[0, -1].argmax()))
                    if len(out[i]) < reqs[i].max_new:
                        active[s] = i
        if not active:
            continue
        rows = sorted(active)
        last = torch.tensor([[out[active[s]][-1]] for s in rows])
        toks = model(last, cache, torch.tensor(rows))[:, -1].argmax(-1).tolist()
        steps, used = steps + 1, used + len(rows)
        for s, t in zip(rows, toks, strict=True):
            i = active[s]
            out[i].append(t)
            if len(out[i]) == reqs[i].max_new:
                del active[s]
    return out, {"decode_steps": steps, "occupancy": used / max(1, steps * slots)}


@torch.inference_mode()
def generate_speculative(target: LM, draft: LM, r: Request, k: int = 4) -> tuple[list[int], dict]:
    """Greedy speculative decoding: the draft proposes k tokens, the target checks them at once."""
    _check(target, [r])
    tc = Cache(target.cfg, 1, target.emb.weight.dtype)
    dc = Cache(draft.cfg, 1, draft.emb.weight.dtype)
    seq = list(r.prompt)
    end = len(seq) + r.max_new
    seq.append(int(target(torch.tensor([seq]), tc)[0, -1].argmax()))
    proposed = accepted = 0
    calls = 1
    while len(seq) < end:
        n = min(k, end - len(seq) - 1)
        props: list[int] = []
        # The draft may lag by more than one token after a fully accepted round.
        feed = seq[int(dc.len[0]) :]
        for _ in range(n):
            props.append(int(draft(torch.tensor([feed]), dc)[0, -1].argmax()))
            feed = props[-1:]
        logits = target(torch.tensor([seq[-1:] + props]), tc)[0]
        calls += 1
        best = logits.argmax(-1).tolist()
        hit = 0
        while hit < n and props[hit] == best[hit]:
            hit += 1
        seq += props[:hit] + [best[hit]]
        proposed, accepted = proposed + n, accepted + hit
        tc.len[0] = len(seq) - 1
        dc.len[0] = min(int(dc.len[0]), len(seq) - 1)
    stats = {"target_calls": calls, "accept_rate": accepted / max(1, proposed)}
    return seq[len(r.prompt) :], stats
