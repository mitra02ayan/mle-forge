# Speculative sampling that preserves the target distribution

A draft model proposes `K` tokens and the target model scores them in one pass. Implement the
accept/reject step, `verify(p, q, draft, generator)`, in `solution.py`.

- `p`: `[N, K + 1, V]`, target probabilities at each position, including the one after the draft
- `q`: `[N, K, V]`, the draft probabilities that `draft` was sampled from
- `draft`: `[N, K]`, the proposed tokens
- `generator`: the only source of randomness you may use

Return `(tokens, count)`:

- `tokens`: `[N, K + 1]`. For row `n`, the first `count[n]` entries are the emitted tokens. The rest
  are ignored.
- `count`: `[N]`, between 1 and `K + 1`: the accepted draft tokens plus one more token.

Requirements:

1. The emitted tokens follow `p` exactly, whatever `q` is.
2. Acceptance is as high as possible: position `i` accepts with probability
   `sum(min(p_i, q_i))`.
3. When every draft token is accepted, the extra token comes from `p[:, K]`.
4. Entries of `p` or `q` can be zero, and `p` can equal `q`. Never produce invalid probabilities.
