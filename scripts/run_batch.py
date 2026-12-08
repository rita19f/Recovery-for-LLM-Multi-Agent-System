#!/usr/bin/env python3
"""Run a reproducible batch of recovery experiments.

The command prints the complete run plan by default. Pass --execute to make API
calls. Every run gets an isolated output directory, and failed or timed-out
runs remain in the batch summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shlex
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from recovery_harness import resolve_llm_settings


REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER = REPO_ROOT / "scripts" / "run_experiment.py"
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def read_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data.get("runs"), list) or not data["runs"]:
        raise ValueError("batch manifest must contain a non-empty runs list")
    repetitions = data.get("repetitions", 1)
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    return data


def resolve_repo_path(raw_path: str) -> Path:
    path = (REPO_ROOT / raw_path).resolve()
    if REPO_ROOT.resolve() not in path.parents:
        raise ValueError(f"path escapes repository: {raw_path}")
    if not path.is_file():
        raise ValueError(f"missing file: {raw_path}")
    return path


def build_command(
    spec: dict[str, Any],
    defaults: dict[str, Any],
    *,
    backend: str,
    output_dir: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(RUNNER),
        str(resolve_repo_path(spec["map"])),
        "--backend",
        backend,
        "--mode",
        spec["mode"],
        "--planning-granularity",
        str(spec.get("planning_granularity", defaults.get("planning_granularity", "chunk"))),
        "--chunk-size",
        str(spec.get("chunk_size", defaults.get("chunk_size", 3))),
        "--timeout",
        str(spec.get("request_timeout", defaults.get("request_timeout", 180))),
        "--output",
        str(output_dir),
    ]
    observation_radius = spec.get(
        "observation_radius", defaults.get("observation_radius")
    )
    if observation_radius is not None:
        command.extend(["--observation-radius", str(observation_radius)])
    fault = spec.get("fault")
    if fault:
        command.extend(["--fault", str(fault)])
    detection_trigger = spec.get(
        "detection_trigger", defaults.get("detection_trigger", "delay")
    )
    if spec["mode"] != "clean":
        command.extend(["--detection-trigger", str(detection_trigger)])
    detection_delay = spec.get(
        "detection_delay_ticks", defaults.get("detection_delay_ticks")
    )
    if (
        detection_trigger == "delay"
        and detection_delay is not None
        and spec["mode"] != "clean"
    ):
        command.extend(["--detection-delay-ticks", str(detection_delay)])
    if spec["mode"] == "selective-recovery":
        dependency_method = spec.get(
            "dependency_method",
            defaults.get("dependency_method", "conservative"),
        )
        command.extend(["--dependency-method", str(dependency_method)])
        if spec.get(
            "paired_recovery_methods",
            defaults.get("paired_recovery_methods", False),
        ):
            command.append("--paired-recovery-methods")
    # Lossy scripted self-reports only make sense without a model.
    scripted_declarations = spec.get(
        "scripted_declarations", defaults.get("scripted_declarations")
    )
    if backend == "scripted" and scripted_declarations:
        command.extend(["--scripted-declarations", str(scripted_declarations)])
    return command


def parse_child_output(stdout: str) -> dict[str, Any]:
    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError:
        return {"status": "error", "error": "runner returned non-JSON stdout"}
    return parsed if isinstance(parsed, dict) else {
        "status": "error",
        "error": "runner returned a non-object JSON value",
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repository_revision() -> dict[str, Any]:
    try:
        top_level = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--show-toplevel"],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        if Path(top_level).resolve() != REPO_ROOT.resolve():
            return {"commit": None, "dirty": None}
        commit = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                text=True,
                capture_output=True,
                check=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically replace a JSON checkpoint in the same directory."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def status_counts(outcomes: list[dict[str, Any]]) -> dict[str, int]:
    return {
        status: sum(
            outcome.get("result", {}).get("status") == status
            for outcome in outcomes
        )
        for status in ("ok", "error", "timeout")
    }


def update_batch_state(
    state: dict[str, Any],
    outcomes: list[dict[str, Any]],
    *,
    active_runs: list[str],
    complete: bool = False,
) -> None:
    state["status"] = "complete" if complete else "running"
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    state["active_runs"] = sorted(active_runs)
    state["completed_runs"] = len(outcomes)
    state["status_counts"] = status_counts(outcomes)
    state["outcomes"] = outcomes
    if complete:
        state["finished_at_utc"] = state["updated_at_utc"]


RUNNER_CRASH_ERRORS = {
    "runner returned non-JSON stdout",
    "runner returned a non-object JSON value",
}


def infrastructure_failure(outcome: dict[str, Any]) -> bool:
    """A run that failed outside the experiment: the endpoint kept failing,
    the process timed out, or the runner crashed without a result. A resume
    reruns these. Errors from the model or harness (EpisodeError) are results
    and are kept."""
    result = outcome.get("result") or {}
    if result.get("status") == "timeout":
        return True
    return result.get("status") == "error" and (
        result.get("error_type") == "LLMTransportError"
        or result.get("error") in RUNNER_CRASH_ERRORS
    )


def set_aside(path: Path, label: str) -> Path | None:
    """Rename an earlier attempt's output directory so a rerun starts clean."""
    if not path.exists():
        return None
    number = 1
    while (target := path.with_name(f"{path.name}.{label}-{number}")).exists():
        number += 1
    path.rename(target)
    return target


def validate_resume_state(
    state: dict[str, Any], expected: dict[str, Any]
) -> list[dict[str, Any]]:
    """Reject a resume whose frozen experiment identity has changed."""
    checked_fields = (
        "schema_version",
        "batch_name",
        "manifest_sha256",
        "repository",
        "python_version",
        "map_sha256",
        "backend",
        "provider",
        "model",
        "endpoint_host",
        "repetitions",
        "planned_runs",
        "planned_run_ids",
    )
    mismatches = [
        field for field in checked_fields if state.get(field) != expected.get(field)
    ]
    if mismatches:
        raise ValueError(
            "cannot resume because frozen batch metadata changed: "
            + ", ".join(mismatches)
        )
    outcomes = state.get("outcomes")
    if not isinstance(outcomes, list):
        raise ValueError("resume checkpoint has no valid outcomes list")
    completed_ids = [outcome.get("run_id") for outcome in outcomes]
    if len(completed_ids) != len(set(completed_ids)):
        raise ValueError("resume checkpoint contains duplicate run IDs")
    unknown = set(completed_ids) - set(expected["planned_run_ids"])
    if unknown:
        raise ValueError(
            "resume checkpoint contains unknown run IDs: "
            + ", ".join(sorted(str(item) for item in unknown))
        )
    return outcomes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--backend", choices=("llm", "scripted", "dry-run"), default="llm"
    )
    parser.add_argument("--repetitions", type=int)
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("--output-root", type=Path)
    output_group.add_argument(
        "--resume",
        type=Path,
        metavar="BATCH_DIRECTORY",
        help="resume an interrupted batch from its batch-state.json checkpoint",
    )
    # A hard-map recovery run can make about 150 model calls; the timeout only
    # guards against a hung process.
    parser.add_argument("--process-timeout", type=int, default=3600)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="number of runs to execute at the same time",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="execute the plan; without this flag, only print commands",
    )
    args = parser.parse_args()
    if args.resume is not None and not args.execute:
        parser.error("--resume requires --execute")
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    manifest_path = args.manifest.resolve()
    manifest = read_manifest(manifest_path)
    repetitions = args.repetitions or manifest.get("repetitions", 1)
    if repetitions < 1:
        parser.error("--repetitions must be positive")
    defaults = manifest.get("defaults", {})
    batch_name = manifest.get("name", manifest_path.stem)
    if not isinstance(batch_name, str) or not SAFE_ID.fullmatch(batch_name):
        raise ValueError("batch name must contain only letters, digits, '_' or '-'")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = (
        args.resume.resolve()
        if args.resume
        else args.output_root.resolve()
        if args.output_root
        else REPO_ROOT / "results" / "batches" / f"{timestamp}-{batch_name}"
    )

    for spec in manifest["runs"]:
        run_id = spec.get("id")
        if not isinstance(run_id, str) or not SAFE_ID.fullmatch(run_id):
            raise ValueError(f"invalid run id: {run_id!r}")
    # Every condition's first repetition runs before any second one, so the
    # repetitions of one condition do not overlap under --jobs. With an
    # order_seed, conditions are also shuffled within each repetition, so map
    # order is not tied to endpoint load.
    order_seed = manifest.get("order_seed")
    schedule = []
    for repetition in range(1, repetitions + 1):
        specs = list(manifest["runs"])
        if order_seed is not None:
            random.Random(f"{order_seed}-{repetition}").shuffle(specs)
        schedule += [(repetition, spec) for spec in specs]

    planned: list[tuple[str, list[str], Path, dict[str, Any]]] = []
    for repetition, spec in schedule:
        run_id = spec["id"]
        instance_id = f"{run_id}-r{repetition:02d}"
        output_dir = output_root / instance_id
        map_path = resolve_repo_path(spec["map"])
        map_data = json.loads(map_path.read_text())
        condition = {
            "condition_id": run_id,
            "repetition": repetition,
            "map": spec["map"],
            "map_id": map_data.get("id"),
            "mode": spec["mode"],
            "fault_id": spec.get("fault"),
            "fault_class": next(
                (
                    fault.get("class", "unspecified")
                    for fault in map_data.get("faults", [])
                    if fault.get("id") == spec.get("fault")
                ),
                None,
            ),
            "fault_role": next(
                (
                    fault.get("role")
                    for fault in map_data.get("faults", [])
                    if fault.get("id") == spec.get("fault")
                ),
                None,
            ),
            "planning_granularity": str(
                spec.get(
                    "planning_granularity",
                    defaults.get("planning_granularity", "chunk"),
                )
            ),
            "chunk_size": int(spec.get("chunk_size", defaults.get("chunk_size", 3))),
            "observation_radius": int(
                spec.get(
                    "observation_radius",
                    defaults.get(
                        "observation_radius", map_data.get("observation_radius")
                    ),
                )
            ),
            "detection_trigger": (
                spec.get(
                    "detection_trigger",
                    defaults.get("detection_trigger", "delay"),
                )
                if spec["mode"] != "clean"
                else None
            ),
            "detection_delay_ticks": (
                spec.get(
                    "detection_delay_ticks",
                    defaults.get("detection_delay_ticks"),
                )
                if spec["mode"] != "clean"
                and spec.get(
                    "detection_trigger",
                    defaults.get("detection_trigger", "delay"),
                )
                == "delay"
                else None
            ),
            "recovery_scope": (
                "mixed-state"
                if spec["mode"] == "full-restart"
                else None
            ),
            "dependency_method": (
                spec.get(
                    "dependency_method",
                    defaults.get("dependency_method", "conservative"),
                )
                if spec["mode"] == "selective-recovery"
                else None
            ),
            "paired_recovery_methods": bool(
                spec.get(
                    "paired_recovery_methods",
                    defaults.get("paired_recovery_methods", False),
                )
                if spec["mode"] == "selective-recovery"
                else False
            ),
        }
        planned.append(
            (
                instance_id,
                build_command(
                    spec, defaults, backend=args.backend, output_dir=output_dir
                ),
                output_dir,
                condition,
            )
        )

    print(f"Batch: {batch_name}")
    print(f"Runs: {len(planned)}")
    for instance_id, command, _, _ in planned:
        print(f"[{instance_id}] {shlex.join(command)}")
    if not args.execute:
        print("Dry run only. Add --execute to start the batch.")
        return 0

    llm = resolve_llm_settings(os.environ) if args.backend == "llm" else None
    if llm is not None:
        allowed = manifest.get("expected_models") or (
            [manifest["expected_model"]] if manifest.get("expected_model") else []
        )
        if allowed and llm["model"] not in allowed:
            raise ValueError(
                f"manifest requires LLM_MODEL in {allowed!r}, got {llm['model']!r}"
            )
        expected_effort = manifest.get("expected_reasoning_effort")
        if expected_effort and llm["reasoning_effort"] != expected_effort:
            raise ValueError(
                f"manifest requires LLM_REASONING_EFFORT={expected_effort!r}, got "
                f"{llm['reasoning_effort']!r}"
            )
        expected_host = manifest.get("expected_endpoint_host")
        actual_host = urllib.parse.urlparse(llm["url"]).hostname
        if expected_host and actual_host != expected_host:
            raise ValueError(
                f"manifest requires endpoint host {expected_host!r}, got "
                f"{actual_host!r}"
            )

    endpoint_host = urllib.parse.urlparse(llm["url"]).hostname if llm else None
    expected_state = {
        "schema_version": 1,
        "batch_name": batch_name,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "repository": repository_revision(),
        "python_version": sys.version,
        "map_sha256": {
            spec["map"]: sha256_file(resolve_repo_path(spec["map"]))
            for spec in manifest["runs"]
        },
        "backend": args.backend,
        "provider": llm["provider"] if llm else None,
        "model": llm["model"] if llm else None,
        "endpoint_host": endpoint_host,
        "repetitions": repetitions,
        "planned_runs": len(planned),
        "planned_run_ids": [instance_id for instance_id, _, _, _ in planned],
    }
    state_path = output_root / "batch-state.json"
    if args.resume:
        if not output_root.is_dir() or not state_path.is_file():
            raise ValueError(
                f"resume directory has no batch-state.json: {output_root}"
            )
        state = json.loads(state_path.read_text())
        outcomes = validate_resume_state(state, expected_state)
        print(
            f"Resuming {len(outcomes)}/{len(planned)} completed runs from "
            f"{output_root}",
            flush=True,
        )
        finished = {outcome.get("run_id") for outcome in outcomes}
        # Older checkpoints record a single active_run.
        interrupted = [
            run_id
            for run_id in state.get("active_runs") or [state.get("active_run")]
            if run_id and run_id not in finished
        ]
        for run_id in interrupted:
            print(f"Re-running interrupted uncheckpointed run: {run_id}", flush=True)
        # Infrastructure failures are rerun; their records stay in the summary
        # under retried_outcomes, with their output moved aside.
        retried = [outcome for outcome in outcomes if infrastructure_failure(outcome)]
        if retried:
            outcomes = [o for o in outcomes if not infrastructure_failure(o)]
            for outcome in retried:
                moved = set_aside(Path(outcome["output_dir"]), "failed")
                state.setdefault("retried_outcomes", []).append(
                    {
                        **outcome,
                        "output_dir": str(moved or outcome["output_dir"]),
                        "retried_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
                print(
                    f"Re-running infrastructure failure: {outcome['run_id']} "
                    f"({outcome['result'].get('error') or outcome['result'].get('status')})",
                    flush=True,
                )
            update_batch_state(state, outcomes, active_runs=[])
            atomic_write_json(state_path, state)
    else:
        output_root.mkdir(parents=True, exist_ok=False)
        state = {
            **expected_state,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        outcomes = []
        update_batch_state(state, outcomes, active_runs=[])
        atomic_write_json(state_path, state)

    # Latency depends on how many runs share the endpoint, so every start or
    # resume records its concurrency, and every outcome records the value it
    # ran under.
    state.setdefault("invocations", []).append(
        {"started_at_utc": datetime.now(timezone.utc).isoformat(), "jobs": args.jobs}
    )
    atomic_write_json(state_path, state)
    completed_ids = {outcome["run_id"] for outcome in outcomes}
    pending = [
        (index, item)
        for index, item in enumerate(planned, start=1)
        if item[0] not in completed_ids
    ]
    active: set[str] = set()
    lock = threading.Lock()

    def execute(index: int, item: tuple[str, list[str], Path, dict[str, Any]]) -> None:
        instance_id, command, output_dir, condition = item
        # Output left by an interrupted attempt of this run is kept aside.
        set_aside(output_dir, "interrupted")
        with lock:
            print(f"Running {index}/{len(planned)}: {instance_id}", flush=True)
            active.add(instance_id)
            update_batch_state(state, outcomes, active_runs=list(active))
            atomic_write_json(state_path, state)
        try:
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                timeout=args.process_timeout,
                check=False,
            )
            outcome = {
                "run_id": instance_id,
                "jobs": args.jobs,
                "return_code": completed.returncode,
                "output_dir": str(output_dir),
                "condition": condition,
                "result": parse_child_output(completed.stdout),
                "stderr": completed.stderr[-4000:],
            }
        except subprocess.TimeoutExpired as exc:
            outcome = {
                "run_id": instance_id,
                "jobs": args.jobs,
                "return_code": None,
                "output_dir": str(output_dir),
                "condition": condition,
                "result": {
                    "status": "timeout",
                    "error": f"process exceeded {args.process_timeout} seconds",
                },
                "stderr": (exc.stderr or "")[-4000:]
                if isinstance(exc.stderr, str)
                else "",
            }
        with lock:
            outcomes.append(outcome)
            active.discard(instance_id)
            update_batch_state(state, outcomes, active_runs=list(active))
            atomic_write_json(state_path, state)

    if args.jobs == 1:
        for index, item in pending:
            execute(index, item)
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for future in [pool.submit(execute, index, item) for index, item in pending]:
                future.result()

    # Runs finish out of order when they overlap; keep the summary in plan order.
    order = {instance_id: index for index, (instance_id, *_rest) in enumerate(planned)}
    outcomes.sort(key=lambda outcome: order.get(outcome["run_id"], len(order)))
    update_batch_state(state, outcomes, active_runs=[], complete=True)
    atomic_write_json(state_path, state)
    summary = dict(state)
    summary_path = output_root / "batch-summary.json"
    atomic_write_json(summary_path, summary)
    print(json.dumps({"status": "complete", "summary": str(summary_path)}, indent=2))
    leftover = sum(infrastructure_failure(outcome) for outcome in outcomes)
    if leftover:
        print(
            f"{leftover} runs failed for infrastructure reasons; rerun with "
            f"--resume {output_root} --execute to retry them.",
            flush=True,
        )
    return 0 if summary["status_counts"]["ok"] == len(outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
