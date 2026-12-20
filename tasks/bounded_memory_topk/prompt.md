# Exact top-k retrieval under a hard memory budget

Implement `topk(queries, keys, k, max_elements)` in `solution.py`.

- `queries`: `[Q, D]`; `keys`: `[N, D]`. The score is the inner product.
- Return `(scores, indices)`, both `[Q, k]`, sorted by score from high to low.
- Ties go to the lower key index.
- No single tensor you allocate may exceed `max_elements` elements. Views of the inputs are free.
- The caller guarantees `1 <= k <= N` and `max_elements >= 4 * Q * k`.

The result must be exact. `torch.topk` does not promise any order for ties.
