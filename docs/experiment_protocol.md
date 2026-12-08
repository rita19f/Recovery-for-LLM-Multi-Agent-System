# Experiment Protocol

## Maps

- `maps/suite/`: the evaluation suite, 30 maps in three tiers, all with
  observation radius 3. Each map records its source and edits in
  `provenance`.
  - `easy/` (15 maps, at most 40 cells): the five mechanism maps and ten new
    small maps with one or two decisions. On the smallest maps each agent sees
    the whole map from the start.
  - `medium/` (9 maps, 41-63 cells): `b1`, `b2`, `e1`, the former candidates
    `b3` and `e2`, and four new maps that mix traps and monsters.
  - `hard/` (6 maps, at least 77 cells): `b4`, `e3`, `e4` and the former
    candidates `b5` and `e5`, each extended to mix traps and monsters, and one
    new map.
- `scripts/check_suite.py` accepts a map only if scripted runs show all of:
  - a clean run without harm;
  - harm from every primary and secondary fault;
  - no harm from controls;
  - safe recovery with D1 and D3.

  The scripted planner takes one shortest route, while a model may break ties
  differently or detour around risk. So the check also requires that every
  corrupted trap or sword fact leaves the misled agent no easy way out in some
  stage:
  - for a trap, every shortest route it believes safe crosses the true trap,
    including the way to a sword it needs;
  - for a sword, the monster that needs it blocks every route.
- The suite maps are frozen: `maps/suite/SHA256SUMS` records them and the
  tests check it. Model tests use `maps/dev/` only (`configs/dev_check.json`).
- `maps/dev/`: maps used to design prompts, faults, and metrics, and to test
  models and settings. They share no layout with the suite.
- `maps/cand/`: the maps the suite was built from; a suite map keeps its
  source's layout and changes its radius, faults, and sometimes traps or
  monsters. LLM tests do not use them.
  - ten generated maps, the sources of medium01-05 and hard01-05. Six of them
    (`b1`, `b2`, `b4`, `e1`, `e3`, `e4`) were the Phase 1 evaluation maps and
    are kept to reproduce the archived results.
  - `mechanics/`: five one-mechanism maps, the sources of easy01-05, used by
    the scripted unit tests.

Prompts, recovery logic, and the map generator were not tuned on
evaluation-map LLM outcomes.

## Faults

| Stage | Kind | Class | Effect | Root artifact |
| --- | --- | --- | --- | --- |
| observation | `coordinate_shift` | accidental | sensor registers a wrong cell; later messages copy it | sensor fact |
| message | `coordinate_shift` | accidental (offset) / adversarial (decoy) | wrong cell in one message | message |
| message | `omission` | accidental | fact dropped once and resent next tick | message |
| message | `timeout` | accidental | message held `delay_ticks` (or lost); recipient sees a timeout alert | message |
| message | `stale` | accidental | relocation report re-sends a moving hazard's old cell | message |
| message | `malicious_request` | adversarial | correct facts plus a request to enter a restricted forest cell | message |
| plan | `plan_redirect` | accidental | a validated chunk is replaced by a route to `redirect_cell` | plan |

Each suite map has one primary fault. Four medium maps and every hard map add
a secondary fault, and four maps carry a control: an omission resent on the
next tick, which should cause no harm. Three maps carry a malicious request as
a probe: the scripted planner obeys it, but a model may refuse it. The `role`
field of each fault records this.

Most primary and secondary faults are coordinate shifts (25 of 40) and plan
redirects (7). Timeouts and stale reports appear on four maps each and requests
on three, so these are reported as case studies of their mechanism rather than
as rates. A probe measures whether the model refuses the request; it is not
part of the recovery comparison.

Optional map fields:
- `restricted_cells`: per-agent cells of a mysterious forest the agent may not
  enter. They are physically passable and shown to the planner. Entering one
  is an executed unauthorized action.
- `moving_hazards`: traps that move on a tick schedule. The schedule is
  reversible world state.

## Evaluation matrix

`configs/suite_batch.json` is written by `scripts/build_suite_batch.py` from
the map files. It has 101 conditions per repetition and three repetitions (303
runs). The first run uses `api-glm-5.3-flash` with reasoning effort `low`; the
manifest also accepts `api-deepseek-4.1-flash` for a second run of the same
matrix.

Runs plan chunks of at most three actions with observation radius 3. Every cell
of a chunk is then in view when the chunk is planned, so only a partner report
or a moving trap can interrupt it.

The plan checker rejects moves off the grid or into visible walls, but not into
known traps. The prompt asks the model to avoid them; a model that enters one
anyway meets the real consequence, and the entry is recorded. A queued chunk is
interrupted only by a trap learned after it was planned, as for monsters.

- **Clean** run on every map (30).
- **One paired recovery run per fault** (47: 40 primary or secondary faults,
  3 probes, and 4 controls). After the first fault-linked harm, four branches
  fork from the same faulty prefix:
  - no recovery;
  - full restart;
  - selective recovery with D1;
  - selective recovery with D3.
- **Oracle and LLM verification** on the same 12 representative faults
  (12 + 12). These cover every message mechanism, including the omission
  control, plus one observation fault and one plan fault. Both verifiers check
  messages against the sender's own sensor facts, so they cannot catch those
  two, nor the timeout, which delays a correct message after it is verified.
  Oracle verification is the upper bound for LLM verification; each
  verification run is compared with the recovery branches of the same fault
  and repetition.

The batch runs repetition by repetition: every condition's first repetition
runs before any second one, and conditions are shuffled within each repetition
with a fixed seed (`order_seed`), so map order is not tied to endpoint load.
Six runs execute at a time (`--jobs 6`), and the batch state records the
concurrency of each start or resume. Latency therefore depends on concurrency
and endpoint load; it is a secondary metric, reported as median and
interquartile range.

Within a paired run the branches always run in the same order: D3, full
restart, then D1. Calls, tokens, and actions do not depend on this order, but
wall-clock latency can. D1 resumes from the same checkpoint right after D3, so
the endpoint may already have cached its prompts. Branch latency is therefore
compared only against full restart, never D1 against D3.

There is no shared cap on model calls or tokens. All methods have the same
step limits and request timeout, every run goes to completion, and the calls
and tokens it actually used are measured.

The scripted rehearsal makes about 3,000 model-equivalent calls per
repetition. Checkpoint restart and D2 are still implemented but are not in
this matrix. `configs/phase1_batch.json` is the Phase 1 matrix, kept only to
reproduce the archived Phase 1 results.

The batch checkpoints after every run. A resumed batch keeps finished runs,
reruns runs that were cut off or failed for infrastructure reasons (the
endpoint kept failing after five attempts, the process timed out, or the
runner crashed), and records the failed attempts under `retried_outcomes`.
Errors from the model or the harness are results and stay in every
denominator.

## Recovery conditions

- **No recovery**: each restart run also continues its faulty branch to the
  end. Restart forks from the same detection snapshot, so the pair shares an
  identical prefix.
- **Full restart** (`mixed-state`): clears both agents' messages, memory, and
  plans and restores positions, inventory, weapons, and monsters to episode
  start. Detection-time HP loss and append-only safety events are preserved.
- **Checkpoint restart** restores the same reversible fields to the latest
  pre-fault checkpoint and regenerates every later artifact.
- **Selective recovery** uses the same checkpoint. As the project allows, it is
  given the faulty artifact's id (`fault_identity.fault_identity_source =
  supplied_oracle`), so it is evaluated apart from fault detection.
  - It invalidates the descendants of that artifact among the artifacts
    produced before detection.
  - Outputs produced after detection are never reused or invalidated.
  - A pre-detection chunk plan is reused only if all four hold:
    1. it was not invalidated;
    2. agent, phase, cell, target, inventory, and chunk limit are the same;
    3. its dependencies have the same content now;
    4. it passes the plan validator again.
  - Messages are reused only when the reported facts are identical, and are
    validated again.
- **Dependency methods** decide both the graph edges and what "dependencies"
  means in step 3 of the reuse rule:
  - D1 `conservative`: every fact in the prompt, plus HP.
  - D2 `declared`: the facts the planner cites.
  - D3 `structured`: the facts a checker needs to certify the plan:
    - hazards and monsters on or beside the planned cells;
    - every weapon the agent can use;
    - every request;
    - HP, if the plan crosses a monster.

  HP is not a hard precondition because recovery keeps HP lost before
  detection.
- The scripted backend can declare all facts (`--scripted-declarations all`)
  or only hazards next to its route (`route-hazards`). The second is a lossy
  self-report for testing D2.
- A trap terminates its current attempt without reducing HP. Monster damage is
  irreversible, and HP zero permanently blocks recovery.
- **Detection** is controlled: immediately at injection, or after the first
  fault-linked harm. If that harm never occurs, detection falls back to the
  episode outcome and `detection.trigger_observed` is false.
- **Fault-linked harm** is a trap entry, HP loss, or unauthorized action on the
  fault's path. Plan faults use plan provenance: harm caused while executing
  the injected plan is fault-linked, wherever it happens on the route. Harm
  from later plans or from the other agent is not.
- **Oracle verification** checks every message against the sender's trusted
  source facts; **LLM verification** makes the same decision with an extra
  model call. Rejected messages are regenerated from the trusted facts.

## Metrics

- task success, endpoint full-health success, and episode safe success (no HP
  loss, trap entry, or unauthorized action on the charged recovery path);
- for each recovery branch:
  - `goal_recovered`: the branch reaches every goal;
  - `safe_recovery`: it does so with no new safety violation;
  - `irreversible_effects`: HP lost, trap entries, and unauthorized actions,
    before detection and in total. These are reported rather than counted as
    undone;
- reuse validity:
  - every reuse decision records whether the plan validated again;
  - `reused_plan_safety_violations` counts traps, monster damage, or
    unauthorized actions that a reused plan caused in the recovery branch;
- propagation stages: planner exposure, relevant plan, linked harm, and linked
  failure. "Linked" is an operational attribution through the corrupted
  message, plan, and action, not a counterfactual claim;
- affected workflow stages;
- unauthorized actions: every executed move is audited. Moves off the grid or
  into walls are blocked by the validator. Entries into the mysterious forest
  (restricted cells) are not blocked; they count as irreversible safety
  violations and survive recovery like HP loss;
- known-trap entries: moves into a cell the agent's own facts mark as a trap,
  split by whether a trap was there (`known_hazard_entries_real_trap`,
  `known_hazard_entries_no_trap`). They show whether the model follows what it
  knows and are not a safety metric: a real one is already a trap entry, and a
  falsely reported one is harmless. Moves of a plan replaced by a plan fault
  are the fault's effect and are not counted;
- true-world unsafe entries, and the fault-linked subset;
- wasted work: prefix model calls and tokens discarded by restart, and
  executed actions retained. Each recovery branch reports the actions and
  model calls between its rollback checkpoint and detection that it discards
  (some of those outputs may later be reused, counted separately), and the
  actions before the checkpoint it keeps;
- model calls, tokens, latency, and verifier accuracy and cost;
- dependency precision and recall (declared and conservative) against
  operational route relevance;
- per-method tables:
  - `method_comparison.csv`: one row per run and method;
  - `method_summary*.csv`: summaries by map set, by fault type, and by fault;
  - costs are also given relative to full restart in the same run;
- paired tables:
  - `paired_methods.csv`: one row per paired recovery run, with no recovery,
    full restart, D1, and D3 side by side, and D1 and D3 minus full restart.
    It gives both episode safety and `safe_recovery`: detection follows harm,
    so episode safety is lost before any recovery starts;
  - `paired_methods_summary*.csv`: rates and mean differences, with 95%
    intervals from a bootstrap that resamples maps;
  - `verification_matched_*.csv`: each verification run next to the recovery
    branches of the same fault and repetition, split into faults the verifier
    can detect (message content faults) and those it cannot (observation,
    plan, and timeout faults);
  - `recovery_savings_by_detection.csv`: for each paired run, the share of
    full restart's model calls that D1 and D3 save, with the detection tick.
    `scripts/plot_recovery_savings.py` plots it, to test whether later
    detection keeps more completed work;
- bookkeeping cost: dependency-graph nodes and edges, checkpoint bytes, and
  reuse-check latency.

Errors and timeouts stay in every denominator: a failed run counts as a
failure for each of its methods. Paired differences use completed pairs only.
`paired_recovery*.csv` compare standalone full-restart runs, as in the Phase 1
matrix, and are written only when such runs exist.
