"""Holds live tensors, so the snapshot drifts as training continues."""

import copy

import torch


def snapshot(run):
    return {
        "model": dict(run.model.state_dict()),
        "optimizer": run.optimizer.state_dict(),
        "scheduler": run.scheduler.state_dict(),
        "sampler": run.sampler.bit_generator.state,
        "ema": run.ema,
        "torch_rng": torch.get_rng_state(),
        "step": run.step,
    }


def restore(run, state):
    state = copy.deepcopy(state)  # training after a restore must not edit the snapshot either
    run.model.load_state_dict(state["model"])
    run.optimizer.load_state_dict(state["optimizer"])
    run.scheduler.load_state_dict(state["scheduler"])
    run.sampler.bit_generator.state = state["sampler"]
    run.ema = state["ema"]
    run.step = state["step"]
    torch.set_rng_state(state["torch_rng"])
