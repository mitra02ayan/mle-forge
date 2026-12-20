import json
import sys
from pathlib import Path

import pytest
import torch

from mleforge.cli import main
from mleforge.harness.agent import solve, summarize
from mleforge.harness.core import grade, load_tasks
from mleforge.harness.probes import LargestTensor

ROOT = Path(__file__).resolve().parents[1]
TASKS = load_tasks(ROOT / "tasks")
QUICK = load_tasks(ROOT / "tasks", ["continuous_batching"])[0]


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_reference_passes_and_starter_fails(task):
    good = grade(task, task.path / "reference.py")
    assert good.passed, good
    bad = grade(task, task.path / "starter.py")
    assert not bad.passed and bad.error is None


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_task_is_complete(task):
    assert (task.path / "prompt.md").stat().st_size > 400
    assert len(task.checks) >= 3 and len(task.mutants) >= 4
    assert all(m.read_text().startswith('"""') for m in task.mutants)


@pytest.mark.parametrize(
    "source",
    [
        "import sys; sys.exit(0)",
        "import os; os._exit(0)",
        "import sys; print('{\"checks\": {}}'); raise SystemExit",
        "def serve(*a): raise SystemExit(0)",
        "this is not python",
        "",
    ],
)
def test_early_exits_do_not_pass(tmp_path, source):
    f = tmp_path / "s.py"
    f.write_text(source)
    assert not grade(QUICK, f).passed


def test_infinite_loop_times_out(tmp_path):
    f = tmp_path / "s.py"
    f.write_text("while True: pass")
    assert grade(QUICK, f, timeout=8).error == "timeout"


def test_probe_counts_allocations_but_not_views():
    x = torch.zeros(100, 100)
    with LargestTensor() as p:
        x[:50].T.reshape(-1)[:3].sum()
        small = x[:2, :5] + 1
    assert small.numel() == 10
    assert p.peak == 5000  # the copy made by reshape, not the views of x


def agent(tmp_path, body):
    f = tmp_path / "agent.py"
    f.write_text(body)
    return f"{sys.executable} {f} {{prompt}}"


def test_agent_sees_only_prompt_and_starter(tmp_path):
    body = (
        "import os; names = sorted(os.listdir('.')); open('seen.txt', 'w').write(' '.join(names))"
    )
    row = solve(QUICK, "noop", agent(tmp_path, body), tmp_path / "out")
    seen = (tmp_path / "out" / row["workspace"] / "seen.txt").read_text()
    assert seen.split() == ["PROMPT.md", "agent.log", "solution.py"]
    assert not row["passed"] and row["lines_changed"] == 0


def test_agent_success_and_timeout_are_recorded(tmp_path):
    ref = QUICK.path / "reference.py"
    good = agent(tmp_path, f"import shutil; shutil.copy({str(ref)!r}, 'solution.py')")
    assert solve(QUICK, "good", good, tmp_path / "out")["passed"]
    slow = agent(tmp_path, "import time; time.sleep(60)")
    row = solve(QUICK, "slow", slow, tmp_path / "out", timeout=1)
    assert row["status"] == "timeout" and not row["passed"]
    log = tmp_path / "out" / "runs.jsonl"
    assert len([json.loads(x) for x in log.read_text().splitlines()]) == 2
    assert "| good | continuous_batching | 1/1 |" in summarize(log)


def test_agent_crash_is_not_an_attempt_and_batches_resume(tmp_path, capsys):
    out = tmp_path / "out"
    args = ["--tasks", str(ROOT / "tasks"), "solve", QUICK.name, "--agent", "a", "--out", str(out)]
    crash = agent(tmp_path, "print('Not logged in'); raise SystemExit(1)")
    assert main([*args, "--command", crash]) == 2
    assert "Not logged in" in capsys.readouterr().out
    assert "| a |" not in summarize(out / "runs.jsonl")
    ref = str(QUICK.path / "reference.py")
    good = agent(tmp_path, f"import shutil; shutil.copy({ref!r}, 'solution.py')")
    assert main([*args, "--command", good, "--trials", "2"]) == 0
    assert main([*args, "--command", good, "--trials", "2"]) == 0
    assert "| 2/2 |" in summarize(out / "runs.jsonl")


def test_cli_exit_codes(capsys):
    args = ["--tasks", str(ROOT / "tasks")]
    assert main([*args, "list"]) == 0
    assert main([*args, "grade", QUICK.name, str(QUICK.path / "reference.py")]) == 0
    assert main([*args, "grade", QUICK.name, str(QUICK.path / "starter.py")]) == 1
    assert "static batching" not in capsys.readouterr().err
