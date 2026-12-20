"""Train the target and draft models; write results/training.json."""

import json
import time
from pathlib import Path

from mleforge.data import make_corpus
from mleforge.model import Config
from mleforge.train import TrainConfig, Trainer

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    corpus = make_corpus()
    out = {"entropy_floor": corpus.floor(), "bigram_baseline": corpus.bigram_loss()}
    print(out, flush=True)
    specs = {"target": Config(), "draft": Config(dim=64, layers=2)}
    for name, cfg in specs.items():
        tr = Trainer(cfg, TrainConfig(), corpus)
        start, curve = time.time(), []
        for _ in range(tr.cfg.steps):
            loss = tr.train_step()
            if tr.step % 250 == 0:
                curve.append({"step": tr.step, "train": loss, "val": tr.evaluate()})
                print(name, curve[-1], flush=True)
        (ROOT / "checkpoints").mkdir(exist_ok=True)
        tr.save(ROOT / "checkpoints" / f"{name}.pt")
        out[name] = {
            "params": sum(p.numel() for p in tr.model.parameters()),
            "val_loss": curve[-1]["val"],
            "gap_to_floor": curve[-1]["val"] - out["entropy_floor"],
            "seconds": round(time.time() - start, 1),
            "curve": curve,
        }
    (ROOT / "results" / "training.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
