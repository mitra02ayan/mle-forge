"""Grades one solution in its own process. Run by the harness, not by hand."""

import importlib.util
import json
import sys
import traceback
from pathlib import Path


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    # Arguments come over stdin and are consumed before the solution is imported, so
    # the solution cannot read the report path or nonce from argv.
    job = json.loads(sys.stdin.readline())
    import torch

    torch.set_num_threads(1)
    grader = load(Path(job["task"]) / "grader.py", "grader")
    checks = {n: f for n, f in vars(grader).items() if n.startswith("check_")}
    results = {}
    try:
        solution = load(Path(job["solution"]), "solution")
    except BaseException as e:  # includes SystemExit raised by a solution
        results = {n: f"import failed: {e!r}" for n in checks}
    else:
        for name, check in checks.items():
            try:
                check(solution, job["seed"])
                results[name] = None
            except BaseException as e:
                line = traceback.extract_tb(e.__traceback__)[-1].lineno
                results[name] = f"{type(e).__name__}: {str(e)[:300]} (line {line})"
    Path(job["report"]).write_text(json.dumps({"nonce": job["nonce"], "checks": results}))


if __name__ == "__main__":
    main()
