# Gradient accumulation that matches the full batch

Switching a job from one large batch to several micro-batches changed its loss curve. The cause is
in `train_step`. Fix it in `solution.py`.

`train_step(model, optimizer, micro_batches, max_norm)`:

- `micro_batches`: list of `(inputs [b, T], labels [b, T])`. Batch sizes and label counts vary.
  Labels equal to `-100` are ignored.
- `model(inputs)` returns logits `[b, T, V]`.
- Take exactly one optimizer step and return the loss as a float.

The update and the returned loss must equal those of one step on the concatenated batch using mean
cross-entropy over all non-ignored labels, with the global gradient norm clipped to `max_norm`.

1. Never run the model on more than one micro-batch at a time.
2. A micro-batch may have no valid labels. At least one in the list has some.
3. Gradients may be left over from earlier work when the function is called. Ignore them.
