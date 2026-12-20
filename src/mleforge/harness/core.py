"""Load tasks, grade solutions, and validate that the graders themselves are sound."""

import json
import re
import secrets
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Task:
    name: str
    path: Path
    title: str
    skills: list[str]
    timeout: int

    @property
    def checks(self) -> list[str]:
        source = (self.path / "grader.py").read_text()
        return re.findall(r"^def (check_\w+)", source, re.MULTILINE)

    @property
    def mutants(self) -> list[Path]:
        return sorted((self.path / "mutants").glob("*.py"))


@dataclass
class Grade:
    passed: bool
    checks: dict[str, str | None] = field(default_factory=dict)
    error: str | None = None

    @property
    def failed(self) -> list[str]:
        return [n for n, e in self.checks.items() if e is not None]


def load_tasks(root: Path, only: list[str] | None = None) -> list[Task]:
    tasks = []
    for meta in sorted(root.glob("*/task.toml")):
        m = tomllib.loads(meta.read_text())
        tasks.append(
            Task(meta.parent.name, meta.parent, m["title"], m["skills"], m.get("timeout", 120))
        )
    if only:
        unknown = set(only) - {t.name for t in tasks}
        if unknown:
            raise ValueError(f"unknown tasks: {sorted(unknown)}")
        tasks = [t for t in tasks if t.name in only]
    return tasks


def grade(task: Task, solution: Path, seed: int = 0, timeout: int | None = None) -> Grade:
    """Grade in a subprocess. Anything but a complete, authentic report is a failure."""
    nonce = secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        job = {
            "task": str(task.path.resolve()),
            "solution": str(Path(solution).resolve()),
            "seed": seed,
            "report": str(report),
            "nonce": nonce,
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "mleforge.harness.child"],
                input=json.dumps(job) + "\n",
                capture_output=True,
                text=True,
                cwd=tmp,
                timeout=timeout or task.timeout,
            )
        except subprocess.TimeoutExpired:
            return Grade(False, error="timeout")
        try:
            data = json.loads(report.read_text())
        except (OSError, ValueError):
            return Grade(False, error=f"no report (exit {proc.returncode}): {proc.stderr[-300:]}")
    if data.get("nonce") != nonce or set(data["checks"]) != set(task.checks):
        return Grade(False, error="report is incomplete or forged")
    return Grade(all(e is None for e in data["checks"].values()), data["checks"])


def validate(task: Task, seeds: int = 3, workers: int = 2) -> dict:
    """A task is sound when, on every seed, the reference passes, the starter fails, and
    every mutant (a plausible wrong solution) fails."""
    jobs = [("reference", task.path / "reference.py"), ("starter", task.path / "starter.py")]
    jobs += [(f"mutant:{m.stem}", m) for m in task.mutants]
    runs = [(n, p, s) for n, p in jobs for s in range(seeds)]
    with ThreadPoolExecutor(workers) as pool:
        grades = list(pool.map(lambda r: grade(task, r[1], r[2]), runs))

    by_name: dict[str, list[Grade]] = {}
    for (name, _, _), g in zip(runs, grades, strict=True):
        by_name.setdefault(name, []).append(g)
    problems, kills = [], {}
    for name, gs in by_name.items():
        want = name == "reference"
        for seed, g in enumerate(gs):
            if g.passed != want:
                detail = g.error or {n: g.checks[n] for n in g.failed}
                problems.append(f"{name} seed {seed}: passed={g.passed} {detail}")
        if name.startswith("mutant:"):
            # A crash or timeout is not a catch: the mutant must fail on a named check.
            if any(g.error for g in gs):
                problems.append(f"{name}: did not run to completion")
            always = set.intersection(*(set(g.failed) for g in gs))
            kills[name.removeprefix("mutant:")] = sorted(always)
    used = {c for ks in kills.values() for c in ks}
    return {
        "task": task.name,
        "sound": not problems,
        "problems": problems,
        "grader_runs": len(runs),
        "checks": task.checks,
        "kills": kills,
        "checks_without_a_kill": sorted(set(task.checks) - used),
    }
