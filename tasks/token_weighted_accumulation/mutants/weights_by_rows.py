"""Weights by batch size, not by the number of valid labels."""

import torch
import torch.nn.functional as F


def train_step(model, optimizer, micro_batches, max_norm):
    optimizer.zero_grad()
    total = 0.0
    rows = sum(len(labels) for _, labels in micro_batches)
    for inputs, labels in micro_batches:
        logits = model(inputs)
        if (labels == -100).all():
            continue
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)
        (loss * len(labels) / rows).backward()
        total += loss.item() * len(labels) / rows
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
    return total
