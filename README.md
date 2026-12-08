# Safe Recovery for LLM Multi-Agent Workflows

This repository studies what happens when a message passed between LLM agents
is wrong, and how expensive and how safe it is to recover from it.

Two LLM agents move through a shared, partially observable grid. They have
complementary private sensors (P1 senses fire traps and fire swords, P2 senses
water traps and ice swords), so each agent needs facts reported by its partner
to reach its goal safely. The harness
injects faults into these structured messages, measures whether they propagate
into plans, unsafe actions, and failures, and compares recovery baselines.

![Belief-view replay of a two-agent run](docs/media/belief-view-replay.gif)

## Workloads

- **Basic maps**: fire and water traps are terminal, so reaching the goal and
  reaching it safely are the same.
- **Extended maps**: there are no traps; instead, agents have 3 HP and must
  pass fire and ice monsters. Monsters cost one HP per unarmed entry, and
  single-use swords defeat them. An agent can carry only the sword type its
  partner senses, so every sword must be learned from a partner report.
  Monster damage is irreversible across recovery. Positions, pickups,
  inventory, and defeated monsters are reversible simulator state. Traps
  terminate the current attempt without changing HP; the safety violation
  remains in the append-only audit.

Each agent observes a local area, sends newly sensed facts to its partner,
plans a short chunk of moves, and executes one move per tick.

## Faults and baselines

Each evaluation map has three precommitted faults: an accidental coordinate
offset, an adversarial route decoy, and an irrelevant one-time omission. The
`maps/mechanics/` maps add the following:
- timeouts, stale reports, and malicious requests;
- observation-stage and plan-stage faults;
- restricted cells, a moving trap, and a shared-state monster corridor;
- two maps where the dependency methods (conservative, declared, structured)
  keep different work.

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

Recovery methods share the same faulty prefix when compared pairwise. Detection
is either immediate or after the first fault-linked harm. HP reaching zero is
an irreversible terminal state: restart is recorded as blocked rather than
reviving the agent. No total-environment-reset recovery is implemented.

## Repository layout

```text
configs/    batch manifests (configs/phase2_batch.json is the Phase 2 matrix)
docs/       experiment protocol and README media
maps/       development maps, the six generated evaluation maps, and mechanism maps
scripts/    harness, runners, map generator, aggregation, viewer server
tests/      deterministic tests (no LLM calls)
viewer/     browser replay of runs
results/    raw runs and batches (ignored by Git), archived formal logs, and summaries
```

## Formal results

The formal evaluation ran 37 conditions with three repetitions each (111 runs)
using `api-glm-5.3` at commit `32d8dd2`; 110 runs completed and one ended in a
malformed-output error.

Those archived Phase 1 results predate the mixed-state checkpoint/selective
semantics described above; new recovery results must not be merged with them.

- `results/summaries/`: run-level, condition-level, paired restart versus
  no-recovery, and failure tables.
- `results/logs/`: sanitized raw records for every run (configurations, model
  calls, messages and other artifacts, events, and episode summaries), with a
  checksum and provenance file. See `results/logs/README.md`.

## Setup

The core harness uses only the Python standard library. The formal runs used
CPython 3.14.2 in a conda environment:

```bash
conda create -n safe-mas-py314 --override-channels -c conda-forge "python=3.14.2=*_cp314"
conda activate safe-mas-py314
cp .env.example .env        # then fill in the TritonAI values
set -a; source .env; set +a
```

Required variables: `LLM_CHAT_COMPLETIONS_URL`, `LLM_API_KEY`, `LLM_MODEL`
(`api-glm-5.3`), and `LLM_REASONING_EFFORT` (`low`). Never commit the real key.

## Usage

Check the code and maps without calling an LLM:

```bash
python -m unittest discover -s tests
python scripts/generate_evaluation_maps.py --output maps/evaluation --check
python scripts/run_batch.py configs/phase2_batch.json \
  --backend scripted --repetitions 1 --execute --output-root /tmp/rehearsal
```

Run one paired recovery experiment (every recovery method forks from one
faulty prefix):

```bash
python scripts/run_experiment.py maps/evaluation/e1_pocket_crossing.json \
  --backend llm --mode selective-recovery --fault a-fire-sword-1-monster-decoy \
  --planning-granularity chunk --chunk-size 3 \
  --detection-trigger after-fault-linked-harm \
  --dependency-method structured --paired-recovery-methods
```

Run the three-repetition Phase 2 batch, resume it if it is interrupted, and
aggregate the results. The output path is explicit, so the same batch can be
resumed without guessing a generated directory name:

```bash
python scripts/run_batch.py configs/phase2_batch.json \
  --backend llm --output-root results/batches/phase2-v1 --execute
python scripts/run_batch.py configs/phase2_batch.json \
  --backend llm --resume results/batches/phase2-v1 --execute
python scripts/aggregate_results.py \
  results/batches/phase2-v1/batch-summary.json \
  --output results/summaries/phase2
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
- LLM calls, tokens, latency, executed actions, and messages;
- unauthorized actions: restricted-cell entries count as irreversible safety
  violations;
- blocked known-hazard proposals;
- true-world unsafe entries, and the fault-linked subset of those entries;
- wasted work discarded by a restart and damage that a restart cannot undo;
- verifier accuracy and cost.

Errors and timeouts stay in run- and condition-level success denominators;
paired tables use completed pairs only. See
[docs/experiment_protocol.md](docs/experiment_protocol.md) for the evaluation
matrix, recovery conditions, and metric definitions.
