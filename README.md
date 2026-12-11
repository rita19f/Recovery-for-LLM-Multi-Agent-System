# Safe Recovery for LLM Multi-Agent Workflows

Two LLM agents cross a shared, partially observable grid. Each senses only half
of the hazards (P1 fire traps and swords, P2 ice ones), so each needs its
partner's reports to reach its goal safely. The harness injects faults into
observations, messages, and plans, traces how they propagate, and compares full
restart with dependency-aware selective recovery.

![Belief-view replay of a two-agent run](docs/media/belief-view-replay.gif)

## Environment

- **Traps** end the current attempt. **Monsters** cost one of an agent's three
  HP unless it carries the matching single-use sword, which only its partner
  can sense. **Forest** cells are restricted, and entering one is an
  unauthorized action.
- Recovery restores positions, pickups, and monsters, but not HP loss or
  recorded safety events.
- The suite has 30 frozen maps in `maps/suite/` (15 easy, 9 medium, 6 hard).
  Each has one primary fault, and some add a secondary fault, a harmless
  control, or a malicious-request probe. [docs/maps.html](docs/maps.html) draws
  every map.

## Methods

| Method | What it does |
| --- | --- |
| No recovery | the faulty run continues to the end |
| Full restart (FR) | restore the restorable state to episode start and rerun the workflow |
| SR-C (`D1` in code) | roll back to the pre-fault checkpoint, invalidate descendants of the faulty artifact with every prompt fact as a dependency, and reuse plans that still validate |
| SR-S (`D3` in code) | the same, with only the dependencies needed to certify the chosen route |
| Oracle / LLM verify | check every message against the sender's trusted facts, or with an extra LLM call |

Recovery starts after the first fault-linked harm and is given the faulty
artifact's id. All recovery branches fork from the same faulty prefix, so they
are compared pairwise. Definitions are in
[docs/experiment_protocol.md](docs/experiment_protocol.md).

## Repository layout

```text
configs/   suite_batch.json (formal suite), dev_check.json (model checks),
           phase1_batch.json (Phase 1)
maps/      suite/ (frozen), dev/ (the only maps for LLM tests), cand/ (sources)
results/   analysis/ (report tables and figure), summaries/, logs/ (raw archives)
scripts/   harness, batch runner, map tools, aggregation, plots, viewer server
tests/     deterministic tests, no LLM calls
viewer/    browser replay of runs
```

## Setup

The harness uses only the Python standard library (formal runs: CPython
3.14.2). Plots need matplotlib.

```bash
cp .env.example .env        # fill in your key, never commit it
set -a; source .env; set +a
```

`LLM_PROVIDER` is `tritonai`, `together`, or `openai`, each with its own key
variable. Set `LLM_MODEL` and `LLM_REASONING_EFFORT`. Other OpenAI-compatible
endpoints use `LLM_CHAT_COMPLETIONS_URL` and `LLM_API_KEY`.

## Usage

```bash
# Checks without an LLM
python -m unittest discover -s tests
python scripts/run_batch.py configs/suite_batch.json --backend scripted \
  --repetitions 1 --jobs 6 --execute --output-root /tmp/rehearsal

# Model checks on the development maps
python scripts/run_batch.py configs/dev_check.json --backend llm --jobs 5 --execute

# Formal suite for one model (101 conditions x 3 repetitions)
python scripts/run_batch.py configs/suite_batch.json --backend llm --jobs 6 \
  --output-root results/batches/suite-glm-v1 --execute
python scripts/aggregate_results.py results/batches/suite-glm-v1/batch-summary.json \
  --output results/summaries/suite/glm
```

An interrupted batch resumes with `--resume results/batches/suite-glm-v1`.
To rebuild the report tables and figure, extract the archives as described in
[results/logs/suite/README.md](results/logs/suite/README.md), then run
`python scripts/analyze_suite.py` and `python scripts/plot_propagation.py`.
Replay a run with `python scripts/serve_viewer.py --port 8765`.

## Results

The formal suite ran 303 runs per model on TritonAI with `api-glm-5.3-flash`,
`api-deepseek-4.1-flash`, and `api-muse-glimmer-30b` at reasoning effort
`low`. Three-model tables are in
[results/analysis/summary.md](results/analysis/summary.md).

| | GLM | DeepSeek | Muse |
|---|---|---|---|
| Clean task success | 90% | 88% | 78% |
| Safe recovery, primary faults: FR / SR-C / SR-S | 91 / 86 / 90% | 89 / 93 / 91% | 85 / 81 / 81% |
| SR-S model calls relative to FR | −23% | −22% | −23% |
| Detectable message faults, safe task success: LLM / oracle verify | 96 / 78% | 89 / 93% | 81 / 81% |

Phase 1 results (`api-glm-5.3`, commit `32d8dd2`) are archived in
`results/summaries/phase1/` and `results/logs/phase1/` and are not merged with
the suite. An exploratory Qwen3-8B run is on the `appendix-qwen-small` branch.
