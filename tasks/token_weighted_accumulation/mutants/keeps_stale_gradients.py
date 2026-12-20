"""Zeroes gradients after the step only, so leftovers leak in."""

import torch
import torch.nn.functional as F


def train_step(model, optimizer, micro_batches, max_norm):
    count = sum(int((labels != -100).sum()) for _, labels in micro_batches)
    total = 0.0
    for inputs, labels in micro_batches:
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum"
        )
        (loss / count).backward()
        total += loss.item() / count
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
    optimizer.zero_grad()
    return total
