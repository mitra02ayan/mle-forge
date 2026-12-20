# Incremental attention with rotary positions and a KV cache

Implement `attend(x, w, n_heads, cache=None)` in `solution.py`.

- `x`: `[B, T, D]`, the next `T` positions of a sequence.
- `w`: dict of `[D, D]` matrices `q`, `k`, `v`, `o`. Project with `x @ w["q"]` and so on.
- Attention is causal multi-head with head size `D / n_heads` and scale `1 / sqrt(head size)`.
- Apply the provided `rope` to queries and keys, using absolute positions that start at 0.
- Return `(y, cache)`, with `y` of shape `[B, T, D]`. The cache format is yours; `None` means empty.

Requirements:

1. Feeding a sequence in chunks of any sizes gives the same outputs as one call on the whole sequence.
2. Decoding one token does not recompute the prefix. With `N` positions in total, no tensor
   allocated in that step may exceed `2 * B * N * D` elements.
3. A cache can be reused. Continuing twice from the same cache (beam search, for example) gives
   independent, correct results.
