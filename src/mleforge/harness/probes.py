"""Deterministic cost probes, used instead of wall-clock limits that flake on busy machines."""

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


class LargestTensor(TorchDispatchMode):
    """Records the largest tensor (in elements) newly allocated by any torch op.

    Views of existing tensors are free, so slicing an input is not counted.
    """

    def __init__(self) -> None:
        super().__init__()
        self.peak = 0
        self.op = ""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        seen = {
            t.untyped_storage()._cdata
            for t in tree_leaves((args, kwargs))
            if isinstance(t, torch.Tensor)
        }
        out = func(*args, **kwargs)
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.untyped_storage()._cdata not in seen:
                if t.numel() > self.peak:
                    self.peak, self.op = t.numel(), str(func)
        return out
