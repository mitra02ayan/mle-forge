# Numerically stable CRF loss for padded batches

`starter.py` computes the negative log-likelihood of a linear-chain CRF, but training with it
produces `inf` and `nan`, and padded batches give wrong values. Fix `crf_nll` in `solution.py`.

- `emissions`: `[B, T, S]`; `transitions`: `[S, S]`, where `[i, j]` scores moving from `i` to `j`.
- `start`, `end`: `[S]`, scores for the first and last real tag.
- `tags`: `[B, T]` integers. Padded positions may hold any value, including `-100`.
- `mask`: `[B, T]` bool. Each row is `True` for its first `n >= 1` positions, then `False`.

Return the mean over the batch of `log Z - score(tags)`. The loss and all gradients must be
finite in float32 when any of the scores (emissions, transitions, start, end) are as large as `1e4`. Do not modify the inputs.
