"""Measure inference throughput and training memory; write results/benchmarks.json.

Needs the checkpoints from scripts/train.py. Every decoder must match naive greedy decoding.
"""

import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mleforge.data import make_corpus
from mleforge.infer import Request, generate_cached, generate_naive, generate_speculative, serve
from mleforge.model import LM, Config
from mleforge.train import load_model

ROOT = Path(__file__).resolve().parents[1]
REPEATS = 3


def timed(fn):
    fn()  # warm-up
    times = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return out, statistics.median(times)


def inference() -> dict:
    target = load_model(ROOT / "checkpoints" / "target.pt")
    draft = load_model(ROOT / "checkpoints" / "draft.pt")
    val = make_corpus().val
    rng = np.random.default_rng(1)
    # Mostly short answers with a tail of long ones, which is what hurts static batching.
    new = np.where(rng.random(64) < 0.75, rng.integers(4, 20, 64), rng.integers(64, 97, 64))
    reqs = [
        Request(val[i, : rng.integers(8, 32)].tolist(), int(n)) for i, n in enumerate(new.tolist())
    ]
    tokens = int(new.sum())
    rows, want = {}, None

    def add(name, fn, **extra):
        nonlocal want
        out, seconds = timed(fn)
        want = out if want is None else want
        same = sum(a == b for a, b in zip(out, want, strict=True))
        rows[name] = {"tokens_per_second": round(tokens / seconds, 1),
                      "identical_requests": f"{same}/{len(reqs)}", **extra}  # fmt: skip
        print(name, rows[name], flush=True)

    add("naive", lambda: [generate_naive(target, r) for r in reqs])
    add("kv_cache", lambda: [generate_cached(target, r) for r in reqs])
    for name, continuous in (("static_batching_8", False), ("continuous_batching_8", True)):
        stats = serve(target, reqs, 8, continuous)[1]
        stats["occupancy"] = round(stats["occupancy"], 3)
        add(name, lambda c=continuous: serve(target, reqs, 8, c)[0], **stats)
    infos = [generate_speculative(target, draft, r)[1] for r in reqs]
    add(
        "speculative_k4",
        lambda: [generate_speculative(target, draft, r)[0] for r in reqs],
        target_calls=sum(i["target_calls"] for i in infos),
        target_calls_without_draft=tokens,
        mean_accept_rate=round(statistics.mean(i["accept_rate"] for i in infos), 3),
    )
    return {"requests": len(reqs), "new_tokens": tokens, "methods": rows}


def peak_mb() -> float:
    scale = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def memory_child(flag: str) -> None:
    """One training configuration per process, because peak RSS never goes down."""
    torch.manual_seed(0)
    cfg = Config(dim=256, layers=8, max_len=512, checkpointing=flag == "on")
    model = LM(cfg).train()
    x = torch.randint(0, cfg.vocab, (16, cfg.max_len + 1))
    base, times = peak_mb(), []
    for _ in range(4):
        model.zero_grad()
        t = time.perf_counter()
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        loss.backward()
        times.append(time.perf_counter() - t)
    grad = sum(p.grad.double().pow(2).sum() for p in model.parameters()).sqrt().item()
    print(
        json.dumps(
            {
                "peak_mb_above_model": round(peak_mb() - base, 1),
                "seconds_per_step": round(statistics.median(times[1:]), 3),
                "grad_norm": grad,
            }
        )
    )


def memory() -> dict:
    out = {}
    for flag in ("off", "on"):
        cmd = [sys.executable, __file__, "--memory-child", flag]
        done = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out[f"checkpointing_{flag}"] = json.loads(done.stdout)
        print(flag, out[f"checkpointing_{flag}"], flush=True)
    return out


def main() -> None:
    env = {"machine": platform.machine(), "system": platform.system(),
           "torch": torch.__version__, "threads": torch.get_num_threads()}  # fmt: skip
    out = {"environment": env, "inference": inference(), "training_memory": memory()}
    (ROOT / "results" / "benchmarks.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--memory-child"]:
        memory_child(sys.argv[2])
    else:
        main()
