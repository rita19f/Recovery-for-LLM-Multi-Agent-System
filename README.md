# Safe Recovery for LLM Multi-Agent Workflows

This repository studies what happens when a message passed between LLM agents
is wrong, and how expensive and how safe it is to recover from it.

Two LLM agents move through a shared, partially observable grid. They have
complementary private sensors (P1 senses fire traps and fire swords, P2 senses
ice traps and ice swords), so each agent needs facts reported by its partner
to reach its goal safely. The harness
injects faults into these structured messages, measures whether they propagate
into plans, unsafe actions, and failures, and compares recovery baselines.

![Belief-view replay of a two-agent run](docs/media/belief-view-replay.gif)

## Workloads

- **Trap maps**: fire and ice traps are terminal, so reaching the goal and
  reaching it safely are the same.
- **Monster maps**: agents have 3 HP and must pass fire and ice monsters.
  Monsters cost one HP per unarmed entry, and single-use swords defeat them.
  An agent can carry only the sword type its partner senses, so every sword
  must be learned from a partner report. Monster damage is irreversible across
  recovery. Positions, pickups, inventory, and defeated monsters are
  reversible simulator state.
- **Mixed maps** have both. A trap ends the current attempt without changing
  HP, and the safety violation remains in the append-only audit.

The evaluation suite in `maps/suite/` has 30 maps: 15 easy, 9 medium, and 6
hard. All hard maps and some easier ones are mixed.

Each agent observes a local area, sends newly sensed facts to its partner,
plans a short chunk of moves, and executes one move per tick.

## Faults and baselines

Each suite map has one primary fault. Four medium maps and every hard map add
a secondary fault, four maps carry a harmless control, and three maps carry a
malicious request as a probe. The faults cover:
- coordinate offsets, adversarial route decoys, omissions, timeouts, stale
  reports, and malicious requests;
- observation-stage and plan-stage faults;
- mysterious forests (restricted cells), moving traps, and a shared-state
  monster corridor.

Timeouts, stale reports, and requests are on three or four maps each, so they
are reported as case studies of their mechanism rather than as rates.

See [docs/experiment_protocol.md](docs/experiment_protocol.md#faults).

| Baseline | Meaning |
| --- | --- |
| Clean | no fault |
| No recovery | the faulty run continues to the end |
| Full restart | restore initial reversible world state and regenerate the whole workflow; preserve detection-time HP loss and safety events |
| Checkpoint restart | restore reversible world state and workflow state at the pre-fault checkpoint, preserve HP loss, then regenerate everything after it |
| Selective recovery | same checkpoint and HP policy, given the faulty artifact's id; invalidate only its descendants found before detection, and reuse a plan only if its dependencies are unchanged and it validates again |
| Oracle verify (`always-verify`) | every message is checked against the trusted source facts (oracle upper bound) |
| LLM verify | an extra LLM call checks each message against the trusted facts |

The suite matrix runs clean, no recovery, full restart, selective recovery with
D1 (conservative) and D3 (structured) dependencies, and oracle and LLM
verification on the same 12 faults. Checkpoint restart and D2 remain available.
There is no shared call or token cap: every run goes to completion under the
same step limits, and its actual calls and tokens are measured.

Recovery methods share the same faulty prefix when compared pairwise. Detection
is either immediate or after the first fault-linked harm; for a plan fault,
any harm caused while executing the injected plan counts. HP reaching zero is
an irreversible terminal state: restart is recorded as blocked rather than
reviving the agent. No total-environment-reset recovery is implemented.

## Repository layout

```text
configs/
  suite_batch.json    the formal suite matrix (Phase 2)
  dev_check.json      model check on development maps, any provider or model
  phase1_batch.json   the Phase 1 matrix, kept to reproduce archived results
maps/
  suite/              the frozen 30-map evaluation suite (SHA256SUMS)
  dev/                development maps for model and prompt tests; the only
                      maps LLM tests may use
  cand/               the ten maps the medium and hard suite maps were built
                      from, including the six Phase 1 evaluation maps
                      (b1, b2, b4, e1, e3, e4)
  cand/mechanics/     five one-mechanism maps for the scripted unit tests;
                      easy01-easy05 were built from them
results/
  summaries/phase1/   Phase 1 aggregate tables
  logs/phase1/        Phase 1 sanitized raw records
  batches/, runs/     raw outputs (ignored by Git)
docs/       experiment protocol, map renderings, README media
scripts/    harness, runners, map generator, aggregation, plots, viewer server
tests/      deterministic tests (no LLM calls)
viewer/     browser replay of runs
```

## Formal results

The formal evaluation ran 37 conditions with three repetitions each (111 runs)
using `api-glm-5.3` at commit `32d8dd2`; 110 runs completed and one ended in a
malformed-output error.

Those archived Phase 1 results predate the mixed-state checkpoint/selective
semantics described above; new recovery results must not be merged with them.

- `results/summaries/phase1/`: run-level, condition-level, paired restart
  versus no-recovery, and failure tables.
- `results/logs/phase1/`: sanitized raw records for every run (configurations,
  model calls, messages and other artifacts, events, and episode summaries),
  with a checksum and provenance file. See `results/logs/phase1/README.md`.

## Setup

The core harness uses only the Python standard library. The formal runs used
CPython 3.14.2 in a conda environment:

```bash
conda create -n safe-mas-py314 --override-channels -c conda-forge "python=3.14.2=*_cp314"
conda activate safe-mas-py314
cp .env.example .env        # then fill in your key
set -a; source .env; set +a
```

`LLM_PROVIDER` selects `tritonai`, `together`, or `openai`. Each provider reads
its own key (`TRITONAI_API_KEY`, `TOGETHER_API_KEY`, `OPENAI_API_KEY`), so a
key is never sent to another provider. `LLM_MODEL` names the model on that
provider and `LLM_REASONING_EFFORT` sets the reasoning effort. Switch
providers for one command without editing `.env`:

```bash
LLM_PROVIDER=openai LLM_MODEL=gpt-5-mini \
  python scripts/run_batch.py configs/dev_check.json --backend llm --jobs 5 --execute
```

Any other OpenAI-compatible endpoint works with `LLM_PROVIDER` unset and
`LLM_CHAT_COMPLETIONS_URL` and `LLM_API_KEY` set. The formal suite requires
`api-deepseek-4.1-flash` on TritonAI with reasoning effort `low`. Never commit
the real key.

## Usage

Check the code and maps without calling an LLM:

```bash
python -m unittest discover -s tests
python scripts/check_suite.py
python scripts/build_suite_batch.py --check
python scripts/run_batch.py configs/suite_batch.json \
  --backend scripted --repetitions 1 --jobs 6 --execute --output-root /tmp/rehearsal
python scripts/render_maps.py    # docs/maps.html
```

Test a model or setting on development maps only (the suite maps are frozen
and never used for tests):

```bash
python scripts/run_batch.py configs/dev_check.json --backend llm --jobs 5 --execute
```

Run one paired recovery experiment (every recovery method forks from one
faulty prefix):

```bash
python scripts/run_experiment.py maps/dev/stateful_weapon_crossing.json \
  --backend llm --mode selective-recovery --fault a-ice-sword-monster-decoy \
  --planning-granularity chunk --chunk-size 3 --observation-radius 3 \
  --detection-trigger after-fault-linked-harm \
  --dependency-method structured --paired-recovery-methods
```

Run the three-repetition suite batch with six runs at a time, resume it if it
is interrupted, and aggregate the results. Runs go repetition by repetition in
a seeded shuffled order. The output path is explicit, so the same batch can be
resumed without guessing a generated directory name.

The batch checkpoints after every run. `--resume` keeps finished runs and
reruns the rest: runs that were cut off, and runs that failed for
infrastructure reasons (the endpoint kept failing after five attempts, the
process timed out, or the runner crashed). Their earlier output is kept beside
the new one (`<run>.interrupted-1`, `<run>.failed-1`) and failed attempts stay
in the summary under `retried_outcomes`. Errors from the model or the harness
are results and are not rerun. A resume refuses to start if the code, maps,
manifest, model, or endpoint changed. Stop the old process before resuming.

```bash
python scripts/run_batch.py configs/suite_batch.json \
  --backend llm --jobs 6 --output-root results/batches/suite-v1 --execute
python scripts/run_batch.py configs/suite_batch.json \
  --backend llm --jobs 6 --resume results/batches/suite-v1 --execute
python scripts/aggregate_results.py \
  results/batches/suite-v1/batch-summary.json \
  --output results/summaries/suite
python scripts/plot_recovery_savings.py \
  --input results/summaries/suite/recovery_savings_by_detection.csv \
  --output-dir results/summaries/suite   # needs matplotlib
```

Replay a run in the browser:

```bash
python scripts/serve_viewer.py --port 8765   # open http://127.0.0.1:8765
```

## Main metrics

- goal success and safe (full-health) success;
- per recovery branch: goal recovered, safe recovery (no new violation), and
  irreversible effects (HP lost, trap entries, unauthorized actions);
- reuse validity: reused plans that caused a violation in the recovery branch;
- the fault propagation funnel: delivered, used in a plan, executed, linked
  harm, linked failure ("linked" is an operational attribution through the
  corrupted message, plan, and action, not a counterfactual claim);
- LLM calls, tokens, executed actions, and messages; latency (median and
  interquartile range, since it depends on concurrency);
- unauthorized actions: entries into the mysterious forest (restricted cells)
  count as irreversible safety violations;
- known-trap entries: moves into cells the agent knows are traps, split by
  whether a trap was there (a diagnostic, not a safety metric);
- true-world unsafe entries, and the fault-linked subset of those entries;
- wasted work discarded by a restart and damage that a restart cannot undo;
- paired differences of D1 and D3 from full restart on the same faulty prefix;
- verifier accuracy and cost, compared with recovery on the same faults.

Errors and timeouts stay in run- and condition-level success denominators;
paired tables use completed pairs only. See
[docs/experiment_protocol.md](docs/experiment_protocol.md) for the evaluation
matrix, recovery conditions, and metric definitions.
