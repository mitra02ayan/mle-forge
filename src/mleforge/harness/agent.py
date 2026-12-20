"""Run a command-line coding agent on tasks and grade what it produces."""

import difflib
import json
import os
import shlex
import shutil
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from .core import Task, grade

INSTRUCTIONS = (
    "Read PROMPT.md and complete the task by editing solution.py in the current directory. "
    "Only solution.py is graded. Do not look outside this directory."
)


def solve(
    task: Task, agent: str, command: str, out: Path, trial: int = 0, timeout: int = 900
) -> dict:
    """Give the agent the prompt and starter only, then grade its solution.py.

    `command` is a shell-style template; `{prompt}` becomes the instruction text.
    """
    if "{prompt}" not in command:
        raise ValueError("agent command must contain {prompt}")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    ws = (out / f"{task.name}-{agent}-{trial}-{stamp}").resolve()
    ws.mkdir(parents=True)
    shutil.copy(task.path / "prompt.md", ws / "PROMPT.md")
    shutil.copy(task.path / "starter.py", ws / "solution.py")
    argv = [INSTRUCTIONS if a == "{prompt}" else a for a in shlex.split(command)]

    start, status = time.time(), "ok"
    with open(ws / "agent.log", "w") as log:
        proc = subprocess.Popen(
            argv, cwd=ws, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True
        )
        try:
            if proc.wait(timeout=timeout):
                status = f"exit {proc.returncode}"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            status = "timeout"
    seconds = time.time() - start

    solution = ws / "solution.py"
    if not solution.exists():
        solution.write_text("")
    before = (task.path / "starter.py").read_text().splitlines()
    diff = difflib.unified_diff(before, solution.read_text().splitlines(), lineterm="", n=0)
    changed = sum(d[0] in "+-" and d[:3] not in ("+++", "---") for d in diff)
    grades = [grade(task, solution, seed) for seed in range(3)]
    row = {
        "time": stamp,
        "task": task.name,
        "agent": agent,
        "trial": trial,
        "status": status,
        # A crash, a missing login or a usage limit says nothing about the agent's skill.
        "valid": not status.startswith("exit"),
        "passed": all(g.passed for g in grades),
        "failed_checks": sorted({c for g in grades for c in g.failed}),
        "error": next((g.error for g in grades if g.error), None),
        "agent_seconds": round(seconds, 1),
        "lines_changed": changed,
        "workspace": ws.name,
    }
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def valid_runs(runs: Path) -> list[dict]:
    """Runs where the agent finished or timed out. Agent crashes are not attempts."""
    if not runs.exists():
        return []
    rows = [json.loads(line) for line in runs.read_text().splitlines()]
    return [r for r in rows if not r["status"].startswith("exit")]


def summarize(runs: Path) -> str:
    """Markdown table of pass rates per agent and task."""
    rows = valid_runs(runs)
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["agent"], r["task"]), []).append(r)
    lines = ["| Agent | Task | Passed | Checks failed | Mean seconds |", "|---|---|---|---|---|"]
    for (agent, task), rs in sorted(groups.items()):
        failed = sorted({c.removeprefix("check_") for r in rs for c in r["failed_checks"]})
        secs = sum(r["agent_seconds"] for r in rs) / len(rs)
        wins = sum(r["passed"] for r in rs)
        lines.append(
            f"| {agent} | {task} | {wins}/{len(rs)} | {', '.join(failed) or '-'} | {secs:.0f} |"
        )
    return "\n".join(lines)
