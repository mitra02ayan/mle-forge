# Checkpointing that resumes a training run bit for bit

A training job is preempted and restarted, and its loss curve changes after the restart. Implement
`snapshot(run)` and `restore(run, state)` in `solution.py` so a resumed run is bit-identical to
one that was never interrupted.

`run` has these attributes:

- `model`: an `nn.Module` with dropout (draws from the global torch RNG)
- `optimizer`: `torch.optim.AdamW`
- `scheduler`: a `torch.optim.lr_scheduler.LambdaLR`
- `sampler`: a `numpy.random.Generator` that picks batches
- `ema`: dict of name to tensor, an exponential moving average of the weights
- `step`: int

Requirements:

1. `snapshot` returns a dict that survives `torch.save` and `torch.load(weights_only=True)`.
2. `restore` works on a freshly built `run` in a process whose RNGs are in any state.
3. A snapshot is frozen: more training after `snapshot` must not change it.
