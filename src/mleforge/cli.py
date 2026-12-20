"""Command line: mleforge list | grade | validate | solve | report."""

import argparse
import json
import sys
from pathlib import Path

from .harness import agent
from .harness.core import grade, load_tasks, validate


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mleforge")
    p.add_argument("--tasks", type=Path, default=Path("tasks"), help="task directory")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list tasks")
    g = sub.add_parser("grade", help="grade one solution file")
    g.add_argument("task")
    g.add_argument("solution", type=Path)
    g.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("validate", help="check that graders are sound")
    v.add_argument("task", nargs="*")
    v.add_argument("--seeds", type=int, default=3)
    v.add_argument("--out", type=Path)
    s = sub.add_parser("solve", help="run a coding agent on tasks")
    s.add_argument("task", nargs="*")
    s.add_argument("--agent", required=True, help="name to record")
    s.add_argument("--command", required=True, help="agent command containing {prompt}")
    s.add_argument("--trials", type=int, default=1)
    s.add_argument("--timeout", type=int, default=900)
    s.add_argument("--out", type=Path, default=Path("workspaces"))
    r = sub.add_parser("report", help="summarize agent runs")
    r.add_argument("runs", type=Path, nargs="?", default=Path("workspaces/runs.jsonl"))
    a = p.parse_args(argv)

    if a.cmd == "report":
        print(agent.summarize(a.runs))
        return 0
    if a.cmd == "list":
        for t in load_tasks(a.tasks):
            print(f"{t.name:28} {len(t.checks)} checks  {len(t.mutants)} mutants  {t.title}")
        return 0
    if a.cmd == "grade":
        result = grade(load_tasks(a.tasks, [a.task])[0], a.solution, a.seed)
        for name, err in result.checks.items():
            print(f"{'FAIL' if err else 'ok':5} {name}{'  ' + err if err else ''}")
        print("PASSED" if result.passed else f"FAILED {result.error or ''}")
        return 0 if result.passed else 1

    tasks = load_tasks(a.tasks, a.task)
    if a.cmd == "validate":
        reports = []
        for t in tasks:
            rep = validate(t, a.seeds)
            reports.append(rep)
            print(f"{'SOUND' if rep['sound'] else 'BROKEN':7} {t.name}", flush=True)
            for problem in rep["problems"]:
                print("   ", problem)
            for m, checks in rep["kills"].items():
                print(f"    {m:28} caught by {', '.join(checks) or 'NOTHING'}")
        if a.out:
            a.out.write_text(json.dumps(reports, indent=2) + "\n")
        return 0 if all(r["sound"] for r in reports) else 1

    ok = True
    done = agent.valid_runs(a.out / "runs.jsonl")
    for t in tasks:
        # Finished trials are kept, so running the same command again resumes the batch.
        have = sum(r["agent"] == a.agent and r["task"] == t.name for r in done)
        for trial in range(have, a.trials):
            row = agent.solve(t, a.agent, a.command, a.out, trial, a.timeout)
            if not row["valid"]:
                print(f"STOPPED {t.name}: agent failed to run ({row['status']}). Its log says:")
                print((a.out / row["workspace"] / "agent.log").read_text()[-500:])
                return 2
            ok &= row["passed"]
            print(
                f"{'PASS' if row['passed'] else 'FAIL'} {t.name} trial {trial} {row['status']}",
                flush=True,
            )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
