import random

EOS = 0


class Engine:
    """Deterministic fake model that enforces the slot protocol."""

    def __init__(self, slots, rate):
        self.slots, self.rate = slots, rate
        self.state, self.steps, self.admitted = {}, 0, []

    def _next(self, history):
        r = random.Random(repr((self.rate, history)))
        token = EOS if r.random() < self.rate else r.randint(1, 50)
        history.append(token)
        return token

    def prefill(self, slot, prompt):
        assert 0 <= slot < self.slots, f"slot {slot} does not exist"
        assert slot not in self.state, f"prefill into occupied slot {slot}"
        self.state[slot] = list(prompt)
        self.admitted.append(tuple(prompt))
        return self._next(self.state[slot])

    def decode(self, slots):
        slots = list(slots)
        assert slots, "decode called with no slots"
        assert len(set(slots)) == len(slots), "duplicate slots"
        assert all(s in self.state for s in slots), "decode on a free slot"
        self.steps += 1
        return [self._next(self.state[s]) for s in slots]

    def free(self, slot):
        assert slot in self.state, f"slot {slot} is already free"
        del self.state[slot]


def alone(prompt, max_new, rate):
    e = Engine(1, rate)
    out = [e.prefill(0, prompt)]
    while out[-1] != EOS and len(out) < max_new:
        out += e.decode([0])
    return out


def fewest_steps(lengths, slots):
    """Simulate greedy refill on decode-step counts only; prefill produces the first token."""
    queue, busy, steps = [n - 1 for n in lengths], [], 0
    while queue or busy:
        while queue and len(busy) < slots:
            n = queue.pop(0)
            if n:
                busy.append(n)
        if busy:
            steps += 1
            busy = [n - 1 for n in busy if n > 1]
    return steps


def workload(seed, n, most):
    r = random.Random(seed)
    return [([i + 1, *r.choices(range(1, 50), k=r.randint(0, 5))], r.randint(1, most))
            for i in range(n)]  # fmt: skip


def run(sol, seed, n, slots, rate, most=40):
    requests = workload(seed, n, most)
    engine = Engine(slots, rate)
    want = [alone(p, m, rate) for p, m in requests]
    return sol.serve(engine, requests, EOS), want, engine, requests


def check_outputs_match(sol, seed):
    for slots, rate in ((1, 0.1), (4, 0.05), (8, 0.0)):
        got, want, _, _ = run(sol, seed, 40, slots, rate)
        assert got == want, f"wrong output with {slots} slots"


def check_finish_at_prefill(sol, seed):
    got, want, engine, _ = run(sol, seed, 50, 3, 0.6, most=2)
    assert got == want, "wrong output when requests finish on their first token"
    assert engine.steps <= fewest_steps([len(w) for w in want], 3), "slots left idle"


def check_decode_steps(sol, seed):
    got, want, engine, _ = run(sol, seed, 60, 6, 0.02)
    limit = fewest_steps([len(w) for w in want], 6)
    assert engine.steps <= limit, f"{engine.steps} decode steps, {limit} needed"


def check_protocol(sol, seed):
    _, _, engine, requests = run(sol, seed, 30, 4, 0.1)
    assert not engine.state, f"slots still occupied: {sorted(engine.state)}"
    assert engine.admitted == [tuple(p) for p, _ in requests], "not admitted in request order"


def check_no_requests(sol, seed):
    assert sol.serve(Engine(4, 0.1), [], EOS) == []
