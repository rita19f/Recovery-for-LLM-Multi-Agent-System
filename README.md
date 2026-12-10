# Safe Recovery for LLM Multi-Agent Workflows

Two LLM agents cross a shared, partially observable grid. Each senses only half
of the world (P1 fire traps and swords, P2 ice ones), so each needs its
partner's reports to reach its goal safely. The harness injects faults into
messages, observations, and plans, traces how they spread into plans and
unsafe actions, and compares the cost and safety of recovery methods.

![Belief-view replay of a two-agent run](docs/media/belief-view-replay.gif)

## Environment

- **Traps** (fire, ice) end the attempt.
- **Monsters** take one of an agent's 3 HP per unarmed entry; a single-use
  sword of the matching type defeats one. An agent can carry only the sword
  type its partner senses.
- **Mysterious forest** cells are off limits; entering one is an unauthorized
  action. Some traps move.

HP loss, trap entries, and unauthorized actions cannot be undone by recovery;
positions, pickups, and defeated monsters are restored. Each tick an agent
observes within radius 3, reports new facts, plans up to three moves at a time,
and makes one move.

The suite (`maps/suite/`, frozen by `SHA256SUMS`) has 30 maps: 15 easy, 9
medium, 6 hard. Each has one primary fault; some add a secondary fault, a
harmless control, or a malicious-request probe. Faults include coordinate
offsets, route decoys, omissions, timeouts, stale reports, malicious requests,
and observation- and plan-stage faults. Timeouts, stale reports, and requests
are on three or four maps each, so they are case studies rather than rates.
[docs/maps.html](docs/maps.html) draws every map.

## Methods

| Method | What it does |
| --- | --- |
| Clean | no fault |
| No recovery | the faulty run continues to the end |
| Full restart | reset the restorable state to the start and rerun the whole workflow |
| Selective recovery | given the faulty artifact's id, roll back to the pre-fault checkpoint, discard its descendants under D1 (conservative; SR-C in the report) or D3 (structured; SR-S in the report) dependencies, and reuse plans that still validate |
| Oracle verify | check every message against the trusted source facts (upper bound) |
| LLM verify | an extra LLM call checks every message |

Recovery starts after the first fault-linked harm (or at the end of the run if
there is none). No recovery, full restart, D1, and D3 fork from the same faulty
prefix, so they are compared pairwise. There is no shared budget: every run
finishes under the same step limits, and its calls, tokens, and time are
measured. Checkpoint restart and D2 are implemented but not in the suite.

Main metrics: clean and safe task success, the fault propagation funnel
(delivered, planned on, executed, linked harm), unauthorized actions, affected
stages, wasted work, LLM calls and tokens, latency, and verifier accuracy and
cost. Definitions are in
[docs/experiment_protocol.md](docs/experiment_protocol.md).

## Repository layout

```text
configs/   suite_batch.json (formal suite), dev_check.json (model checks),
           phase1_batch.json (Phase 1)
maps/      suite/ (frozen), dev/ (the only maps LLM tests may use),
           cand/ (sources of the suite maps; cand/mechanics/ for unit tests)
results/   summaries/ and logs/ (committed), batches/ and runs/ (ignored)
scripts/   harness, runners, map tools, aggregation, plots, viewer server
tests/     deterministic tests, no LLM calls
viewer/    browser replay of runs
```

## Setup

The harness uses only the Python standard library; the formal runs use
CPython 3.14.2.

```bash
conda create -n safe-mas-py314 --override-channels -c conda-forge "python=3.14.2=*_cp314"
conda activate safe-mas-py314
cp .env.example .env        # fill in your key, never commit it
set -a; source .env; set +a
```

`LLM_PROVIDER` is `tritonai`, `together`, or `openai`, and each reads only its
own key (`TRITONAI_API_KEY`, `TOGETHER_API_KEY`, `OPENAI_API_KEY`). Set
`LLM_MODEL` and `LLM_REASONING_EFFORT`. Other OpenAI-compatible endpoints use
`LLM_CHAT_COMPLETIONS_URL` and `LLM_API_KEY`. The formal suite ran on
TritonAI with effort `low` with `api-glm-5.3-flash`, `api-deepseek-4.1-flash`,
and `api-muse-glimmer-30b`.

## Usage

Check without an LLM:

```bash
python -m unittest discover -s tests
python scripts/check_suite.py
python scripts/run_batch.py configs/suite_batch.json --backend scripted \
  --repetitions 1 --jobs 6 --execute --output-root /tmp/rehearsal
```

Test a model on the development maps:

```bash
LLM_PROVIDER=openai LLM_MODEL=gpt-5-mini \
  python scripts/run_batch.py configs/dev_check.json --backend llm --jobs 5 --execute
```

Run the suite (101 conditions, 3 repetitions), then aggregate and plot
(the plot needs matplotlib):

```bash
python scripts/run_batch.py configs/suite_batch.json \
  --backend llm --jobs 6 --output-root results/batches/suite-glm-v1 --execute
python scripts/aggregate_results.py results/batches/suite-glm-v1/batch-summary.json \
  --output results/summaries/suite/glm
python scripts/plot_recovery_savings.py results/summaries/suite/glm
python scripts/analyze_suite.py   # three-model tables in results/analysis/
python scripts/plot_propagation.py # report propagation heatmap
```

If the batch stops, stop any leftover process and resume with
`--resume results/batches/suite-glm-v1` in place of `--output-root ...`. Finished
runs are kept; interrupted runs and infrastructure failures (endpoint errors,
timeouts, crashes) are rerun, and the failed attempts stay in the summary.
Model and harness errors are results and are not rerun. Resume refuses if the
code, maps, model, or endpoint changed, so do not edit the repository while a
batch runs.

Replay a run: `python scripts/serve_viewer.py --port 8765`, then open
http://127.0.0.1:8765.

## Results

- Phase 1 (archived): 37 conditions × 3 repetitions with `api-glm-5.3` at
  commit `32d8dd2`, 110 of 111 runs completed. Tables in
  `results/summaries/phase1/`, sanitized raw records in `results/logs/phase1/`.
  They predate the current recovery semantics and are not merged with suite
  results.
- Suite (Phase 2): 303 runs per model, run at commits `9b91a28` (GLM),
  `d25da6f` (DeepSeek) and `ce91eed` (Muse) with the same experiment code.
  Tables and plots in `results/summaries/suite/<model>/`; three-model report
  tables in `results/analysis/`; sanitized raw records in `results/logs/suite/`
  (extract them to `results/batches/` before running `analyze_suite.py`).
  Recovery rates use runs whose fault fired and whose four branches finished.

  | | GLM | DeepSeek | Muse |
  |---|---|---|---|
  | Clean success | 90% | 88% | 78% |
  | Primary fault, no recovery, safe | 7% | 5% | 1% |
  | Safe recovery, primary: full restart / D1 / D3 | 91 / 86 / 90% | 89 / 93 / 91% | 85 / 81 / 81% |
  | Safe recovery, secondary: full restart / D1 / D3 | 54 / 65 / 77% | 77 / 73 / 67% | 57 / 32 / 46% |
  | D3 LLM calls vs full restart (primary) | −23% | −22% | −23% |
  | Detectable faults, safe: LLM verify / oracle | 96 / 78% | 89 / 93% | 81 / 81% |

  On primary faults D3 stays within 4 points of full restart (no difference is
  significant) with about 23% fewer calls; secondary faults have no consistent
  winner. LLM verify made the same decision as the oracle on every run.
  Limitations: 14 / 0 / 2 runs stopped on model errors, two faults never fired
  in 3 / 5 / 6 runs, and Muse's hidden reasoning is not in its token counts.
