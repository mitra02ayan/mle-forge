# mle-forge

Two things in one repo:

1. **A small LLM stack in PyTorch**, written from scratch: transformer, trainer, KV cache, continuous
   batching and speculative decoding.
2. **Eight ML engineering tasks with automatic graders**, plus a runner that gives them to a coding
   agent. The graders are tested too: each one must reject every planted wrong solution.

Everything runs on a laptop CPU.

## Results

Measured on a 2-core x86 Linux machine without a GPU. Raw numbers are in [`results/`](results).

**Training, graded against a known optimum.** The corpus is a synthetic order-2 Markov chain, so the
lowest possible validation loss can be computed exactly.

| Model | Parameters | Validation loss (nats) | Gap to the floor |
|---|---|---|---|
| Entropy floor | - | 1.249 | 0 |
| Target (4 layers) | 726K | 1.264 | 0.015 |
| Draft (2 layers) | 92K | 1.300 | 0.051 |
| Bigram baseline | - | 3.209 | 1.960 |

**Inference.** 64 requests, 2,134 new tokens, greedy decoding. Every method returned exactly the same
tokens as naive decoding on 64 of 64 requests.

| Method | Tokens/s | Speed-up | Notes |
|---|---|---|---|
| Naive | 642 | 1.0x | recomputes the prefix for every token |
| KV cache | 1,037 | 1.6x | |
| Speculative, k=4 | 1,428 | 2.2x | 542 target calls instead of 2,134 |
| Static batching, 8 slots | 2,140 | 3.3x | 37% of slots busy |
| Continuous batching, 8 slots | 4,611 | 7.2x | 89% of slots busy |

**Training memory.** 8 layers, 512 tokens, batch of 16.

| Activation checkpointing | Peak memory above the model | Seconds per step |
|---|---|---|
| Off | 2,429 MB | 2.22 |
| On | 889 MB (-63%) | 2.82 (+27%) |

The gradient norm is the same in both runs.

## The tasks

| Task | What goes wrong in practice |
|---|---|
| `kv_cache_attention` | Positions restart per chunk; chunks see the future; beams corrupt each other |
| `bounded_memory_topk` | The score matrix does not fit; ties come back in random order |
| `stable_crf_loss` | Overflow to `inf`; padding leaks into the loss |
| `bit_exact_resume` | RNG, schedule, sampler or EMA is missing from the checkpoint |
| `token_weighted_accumulation` | Averaging micro-batch means changes the gradient |
| `continuous_batching` | Slots sit idle; requests that finish at prefill are mishandled |
| `speculative_sampling` | Output looks right but follows the wrong distribution |
| `point_in_time_features` | Late and corrected events leak the future into training data |

Each task folder has a `prompt.md`, a `starter.py`, a `reference.py`, a `grader.py` and `mutants/`.

### How the graders are tested

A grader that passes a wrong answer is worse than no grader. `mleforge validate` runs every grader on:

- the reference, which must pass
- the starter, which must fail
- each mutant, a plausible wrong solution, which must fail on a named check and not by crashing

The suite has 43 mutants across 37 checks. All mutants are caught on three seeds.
[`results/validation.json`](results/validation.json) records which check catches which mutant, and
lists the checks that no mutant exercises yet.

Validation found a real gap while this suite was being built. A CRF solution that rescales
probabilities instead of working in log space passed, because the grader only used large emissions.
The prompt and grader now cover large transitions as well, and that solution is a mutant.

Design choices:

- **Independent oracles.** Graders compare with slow, simple implementations (path enumeration, a
  warehouse replay, loop-based attention), not with the reference solution.
- **Cost is counted, not timed.** Memory and speed limits use allocated tensor sizes and step
  counts, so they do not flake on a busy machine.
- **Statistical checks have wide margins.** A wrong sampler misses the limit by a lot, and a correct
  one does not fail by chance.

## Run it

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
mleforge list
mleforge validate
```

Reproduce the results. Training comes first, because the benchmark loads its checkpoints.

```bash
python scripts/train.py
python scripts/benchmark.py
```

## Evaluate a coding agent

The agent works in a new folder that holds only the prompt and the starter. Its `solution.py` is then
graded on three seeds. `{prompt}` is replaced by the instructions.

```bash
mleforge solve --agent claude-code --trials 3 \
  --command 'claude -p {prompt} --permission-mode acceptEdits'
mleforge report
```

If the agent itself fails to run (no login, usage limit), the batch stops and that run is not counted.
Run the same command again to continue where it stopped.

Any command-line agent works. Logs and solutions are kept in `workspaces/`.

### Results: Claude Code with Sonnet 4.6

3 attempts per task, 24 in total, run on 21 Dec 2026. Each solution was graded on three seeds.
Raw records are in [`results/agent_runs.jsonl`](results/agent_runs.jsonl).

| Task | Passed | What went wrong |
|---|---|---|
| `bounded_memory_topk` | 3/3 | |
| `kv_cache_attention` | 3/3 | |
| `speculative_sampling` | 3/3 | |
| `stable_crf_loss` | 3/3 | |
| `token_weighted_accumulation` | 3/3 | |
| `point_in_time_features` | 2/3 | Counted an event under its old customer after a correction moved it |
| `continuous_batching` | 1/3 | Dropped queued requests when one slot was free; left slots idle |
| `bit_exact_resume` | 1/3 | Snapshot held live weights, so it changed as training continued |
| **Total** | **19/24 (79%)** | |

Every failure was rerun by hand to confirm the bug was in the agent's code and not the grader. In
each failed attempt, the agent's own summary said the requirement was met.

## Limits

- **This is not a security sandbox.** A solution runs in the same process as its grader. Early exits,
  printed results and missing reports count as failures, but code written to tamper with the grader
  could succeed. An agent could also read the references if it leaves its folder. For untrusted
  agents, use a container without this repo in it.
- **The models are tiny and the data is synthetic.** The speed-ups show that the methods work. They
  do not predict GPU numbers for large models.
- **Benchmarks cover one machine.** Expect different ratios on yours.

## Layout

```
src/mleforge/            model, data, trainer, inference
src/mleforge/harness/    grading, validation, cost probes, agent runner
tasks/                   the eight tasks
scripts/                 training and benchmarks
tests/                   tests for the stack and the harness
```

Built with the help of a coding agent (Claude).
