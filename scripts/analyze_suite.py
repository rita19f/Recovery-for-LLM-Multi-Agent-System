#!/usr/bin/env python3
"""Report tables for the formal suite, one column per model.

Reads the aggregated summaries in results/summaries/suite/<model>/ and, when
the local batch folders exist, a few raw files (batch state for retried
attempts; calls.json for where errors stopped; episode-summary.json for
shared-state changes before detection and branch failure types). Nothing is
changed. Writes CSV tables and summary.md to the output folder.

Counting rules:
- A paired recovery run is analysed when it completed and its fault fired.
  Runs whose fault never fired are reported separately, not as recovery
  failures, and runs that stopped on an error are reported in the run
  accounting and in a sensitivity row that counts them as failures.
- Differences against full restart use the same run (shared faulty prefix),
  with 95% intervals from a bootstrap that resamples maps.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from aggregate_results import cluster_bootstrap_ci

MODELS = {"glm": "GLM", "deepseek": "DeepSeek", "muse": "Muse"}
BATCHES = {"glm": "suite-glm-v1", "deepseek": "suite-deepseek-v1", "muse": "suite-muse-v1"}
METHODS = ("no_recovery", "full_restart", "selective_conservative", "selective_structured")
SELECTIVE = ("selective_conservative", "selective_structured")
LABEL = {
    "no_recovery": "No recovery",
    "full_restart": "Full restart",
    "selective_conservative": "D1",
    "selective_structured": "D3",
}
STAGES = ("observation", "message", "plan")


def truth(value: Any) -> bool:
    return value in ("True", "true", "1", True)


def num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def share(rows: list[Any], test: Callable[[Any], bool]) -> float | None:
    return round(sum(map(test, rows)) / len(rows), 4) if rows else None


def mean(values: Iterable[float | None]) -> float | None:
    found = [value for value in values if value is not None]
    return round(statistics.fmean(found), 4) if found else None


def median(values: Iterable[float | None]) -> float | None:
    found = [value for value in values if value is not None]
    return round(statistics.median(found), 4) if found else None


def mean_ci(pairs: list[tuple[str, float]]) -> tuple[float | None, float | None, float | None]:
    """Mean of per-run values with a map-clustered 95% interval."""
    by_map: dict[str, list[float]] = defaultdict(list)
    for map_id, value in pairs:
        by_map[map_id].append(value)
    values = [value for _, value in pairs]
    if not values:
        return None, None, None
    low, high = cluster_bootstrap_ci(by_map)
    return round(statistics.fmean(values), 4), low, high


def group_keys(run: dict[str, str]) -> list[str]:
    """Analysis groups a recovery run belongs to."""
    role = run["fault_role"]
    keys = [role]
    if role in ("primary", "secondary"):
        keys += [f"{role}/{run['fault_class']}", f"{role}/{run['fault_stage']}", "faulty", f"faulty/{run['fault_class']}", f"faulty/{run['fault_stage']}"]
    return keys


def branch_keys(run: dict[str, str], branch: dict[str, dict[str, str]]) -> list[str]:
    """group_keys plus, for primary faults, whether selective recovery kept
    executed actions (resumed mid-run) or rolled back to before any action.
    D1 and D3 share the checkpoint, so D3's count stands for both."""
    keys = group_keys(run)
    if run["fault_role"] == "primary":
        kept = (num(branch.get("selective_structured", {}).get("retained_executed_actions")) or 0) > 0
        keys.append("primary/kept-actions" if kept else "primary/no-kept-actions")
    return keys


GROUP_ORDER = [
    "faulty", "faulty/accidental", "faulty/adversarial",
    *(f"faulty/{stage}" for stage in STAGES),
    "primary", "primary/accidental", "primary/adversarial",
    *(f"primary/{stage}" for stage in STAGES),
    "primary/kept-actions", "primary/no-kept-actions",
    "secondary", *(f"secondary/{stage}" for stage in STAGES),
    "control", "probe",
]
# Recovery branches as named in episode-summary.json attempt summaries.
SCOPES = {
    "full_restart": "comparison-full-restart",
    "selective_conservative": "comparison-selective-conservative",
    "selective_structured": "selective-structured",
}
HARMS = ("hp_lost", "trap_entries", "unauthorized_actions")


class Model:
    def __init__(self, key: str, summaries: Path, batches: Path) -> None:
        folder = summaries / key
        self.key, self.name = key, MODELS[key]
        self.runs = read_csv(folder / "run_level.csv")
        self.by_id = {run["run_id"]: run for run in self.runs}
        self.methods = read_csv(folder / "method_comparison.csv")
        self.verify = read_csv(folder / "verification_matched_comparison.csv")
        self.batch = batches / BATCHES[key]
        state = self.batch / "batch-state.json"
        self.retried = len(json.loads(state.read_text()).get("retried_outcomes", [])) if state.exists() else None
        self._episodes: dict[str, dict[str, Any] | None] = {}

    def episode(self, run_id: str) -> dict[str, Any] | None:
        """The run's episode-summary.json from the local batch, if present."""
        if run_id not in self._episodes:
            path = self.batch / run_id / "episode-summary.json"
            self._episodes[run_id] = json.loads(path.read_text()) if path.exists() else None
        return self._episodes[run_id]

    def recovery_runs(self) -> list[dict[str, str]]:
        return [run for run in self.runs if run["mode"] == "selective-recovery"]

    def analysable(self, run: dict[str, str]) -> bool:
        return run["run_status"] == "ok" and truth(run["fault_injected"])

    def branches(self) -> dict[str, dict[str, dict[str, str]]]:
        """run_id -> method -> row, for analysable paired recovery runs."""
        output: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
        for row in self.methods:
            run = self.by_id.get(row["run_id"])
            if run and truth(row["paired_prefix"]) and run["mode"] == "selective-recovery" and self.analysable(run):
                output[row["run_id"]][row["method"]] = row
        return output


def accounting(model: Model) -> dict[str, Any]:
    runs = model.runs
    recovery = model.recovery_runs()
    verify = [run for run in runs if run["mode"] in ("llm-verify", "always-verify")]
    clean = [run for run in runs if run["mode"] == "clean"]
    return {
        "model": model.name,
        "planned": len(runs),
        "ok": sum(run["run_status"] == "ok" for run in runs),
        "model_error": sum(run["run_status"] == "error" for run in runs),
        "timeout": sum(run["run_status"] == "timeout" for run in runs),
        "retried_infrastructure_attempts": model.retried,
        "clean_planned": len(clean),
        "clean_ok": sum(run["run_status"] == "ok" for run in clean),
        "recovery_planned": len(recovery),
        "recovery_ok": sum(run["run_status"] == "ok" for run in recovery),
        "recovery_fault_not_fired": sum(run["run_status"] == "ok" and not truth(run["fault_injected"]) for run in recovery),
        "recovery_analysed": sum(model.analysable(run) for run in recovery),
        "verify_planned": len(verify),
        "verify_ok": sum(run["run_status"] == "ok" for run in verify),
    }


BRANCH_TAGS = (
    ("full-restart", "Full restart"),
    ("conservative", "D1"),
    ("structured", "D3"),
    ("attempt-1", "Before fork"),
)


def error_location(model: Model, run: dict[str, str]) -> str:
    """Where a failed run stopped. Paired branches run in the order D3, full
    restart, D1 after the shared prefix; the last call's artifact tells which
    one was running. Clean and verification runs have no branches."""
    if run["mode"] != "selective-recovery":
        return "Whole run"
    path = model.batch / run["run_id"] / "calls.json"
    if not path.exists():
        return "Unknown"
    for call in reversed(json.loads(path.read_text())):
        tag = str(call.get("produced_artifact_id") or call.get("recovery_request_key") or "").split(":")[0]
        for marker, label in BRANCH_TAGS:
            if marker in tag:
                return label
    return "Unknown"


def error_rows(model: Model) -> list[dict[str, Any]]:
    return [
        {
            "model": model.name,
            "run_id": run["run_id"],
            "mode": run["mode"],
            "fault_role": run["fault_role"] or "clean",
            "stopped_in": error_location(model, run),
            "error": run["error"][:160],
        }
        for run in model.runs
        if run["run_status"] != "ok"
    ]


def clean_rows(model: Model) -> list[dict[str, Any]]:
    """Clean runs; errors count as failures."""
    output = []
    for tier in ("easy", "medium", "hard", "all"):
        runs = [run for run in model.runs if run["mode"] == "clean" and (tier == "all" or run["map_id"].startswith(tier))]
        ok = [run for run in runs if run["run_status"] == "ok"]
        output.append({
            "model": model.name,
            "tier": tier,
            "n": len(runs),
            "errors": len(runs) - len(ok),
            "goal_rate": share(runs, lambda run: run["run_status"] == "ok" and truth(run["final_success"])),
            "safe_rate": share(runs, lambda run: run["run_status"] == "ok" and truth(run["episode_safe_success"])),
            "llm_calls_mean": mean(num(run["llm_calls"]) for run in ok),
            "tokens_mean": mean(num(run["total_tokens"]) for run in ok),
            "plan_repair_calls_mean": mean(num(run["plan_repair_calls"]) for run in ok),
        })
    return output


FUNNEL = (
    ("delivered", "fault_delivered_to_recipient"),
    ("exposed_to_planner", "fault_exposed_to_planner"),
    ("consumed", None),
    ("route_relevant_plan", "fault_structured_route_relevant_plan"),
    ("executed", "fault_structured_route_relevant_executed"),
    ("harm", "fault_linked_harm"),
    ("failure", "fault_linked_failure"),
)


def propagation_rows(model: Model) -> list[dict[str, Any]]:
    """Fault propagation in the faulty prefix (the no-recovery trajectory)."""
    no_recovery = {row["run_id"]: row for row in model.methods if row["method"] == "no_recovery"}
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for run in model.recovery_runs():
        if run["run_status"] == "ok":
            for key in group_keys(run):
                groups[key].append(run)
    output = []
    for key in GROUP_ORDER:
        runs = groups.get(key, [])
        if not runs:
            continue
        fired = [run for run in runs if truth(run["fault_injected"])]
        row: dict[str, Any] = {"model": model.name, "group": key, "n_ok": len(runs), "fired": len(fired)}
        for name, field in FUNNEL:
            test = (
                (lambda run: truth(run["fault_explicitly_consumed"]) or truth(run["fault_structurally_consumed"]))
                if field is None
                else (lambda run, field=field: truth(run[field]))
            )
            row[name] = sum(map(test, fired))
            row[f"{name}_rate"] = share(fired, test)
        base = [no_recovery.get(run["run_id"], {}) for run in fired]
        row["no_recovery_goal_rate"] = share(base, lambda item: truth(item.get("goal_reached")))
        row["no_recovery_safe_rate"] = share(base, lambda item: truth(item.get("safe_success")))
        row["runs_with_unauthorized_actions"] = sum((num(run["unauthorized_actions"]) or 0) > 0 for run in fired)
        output.append(row)
    return output


def pre_detection_harm(row: dict[str, str]) -> bool:
    return any((num(row.get(field)) or 0) > 0 for field in ("pre_detection_hp_lost", "pre_detection_trap_entries", "pre_detection_unauthorized_actions"))


def recovery_rows(model: Model) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    branches = model.branches()
    groups: dict[str, list[str]] = defaultdict(list)
    for run_id, branch in branches.items():
        for key in branch_keys(model.by_id[run_id], branch):
            groups[key].append(run_id)
    errored = defaultdict(int)
    for run in model.recovery_runs():
        if run["run_status"] != "ok":
            for key in group_keys(run):
                errored[key] += 1
    rates, diffs = [], []
    for key in GROUP_ORDER:
        run_ids = groups.get(key, [])
        if not run_ids:
            continue
        sample = [branches[run_id] for run_id in run_ids]
        map_of = {run_id: model.by_id[run_id]["map_id"] for run_id in run_ids}
        harmed = share(sample, lambda item: pre_detection_harm(item.get("full_restart", {})))
        for method in METHODS:
            rows = [item.get(method, {}) for item in sample]
            recovery = method != "no_recovery"
            goal_field = "goal_recovered" if recovery else "goal_reached"
            rates.append({
                "model": model.name,
                "group": key,
                "method": LABEL[method],
                "n": len(rows),
                "errored_runs": errored[key],
                "goal_rate": share(rows, lambda row: truth(row.get(goal_field))),
                "safe_recovery_rate": share(rows, lambda row: truth(row.get("safe_recovery"))) if recovery else None,
                "episode_safe_rate": share(rows, lambda row: truth(row.get("safe_success"))),
                "pre_detection_harm_rate": harmed,
                "llm_calls_mean": mean(num(row.get("llm_calls")) for row in rows),
                "tokens_mean": mean(num(row.get("total_tokens")) for row in rows),
                "latency_s_median": (lambda value: value and round(value / 1000, 1))(median(num(row.get("latency_ms")) for row in rows)),
                "retained_actions_mean": mean(num(row.get("retained_executed_actions")) for row in rows),
                "wasted_llm_calls_mean": mean(num(row.get("wasted_llm_calls")) for row in rows),
                # Errors count as failures for every method (sensitivity).
                "goal_rate_errors_as_failures": round(sum(truth(row.get(goal_field)) for row in rows) / (len(rows) + errored[key]), 4),
            })
        full = {run_id: branches[run_id].get("full_restart", {}) for run_id in run_ids}
        for method in SELECTIVE:
            row: dict[str, Any] = {"model": model.name, "group": key, "method": LABEL[method], "n": len(run_ids)}
            for metric, field, binary in (
                ("goal", "goal_recovered", True),
                ("safe_recovery", "safe_recovery", True),
                ("llm_calls", "llm_calls", False),
                ("tokens", "total_tokens", False),
            ):
                pairs = []
                for run_id in run_ids:
                    value, reference = branches[run_id].get(method, {}).get(field), full[run_id].get(field)
                    if binary:
                        pairs.append((map_of[run_id], float(truth(value)) - float(truth(reference))))
                    elif num(value) is not None and num(reference) is not None:
                        pairs.append((map_of[run_id], num(value) - num(reference)))
                mid, low, high = mean_ci(pairs)
                row[f"{metric}_diff"], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = mid, low, high
                if not binary:
                    reference_mean = mean(num(full[run_id].get(field)) for run_id in run_ids)
                    row[f"{metric}_diff_share"] = round(mid / reference_mean, 4) if mid is not None and reference_mean else None
            diffs.append(row)
    return rates, diffs


POOLED_GROUPS = (
    "primary", "primary/accidental", "primary/adversarial",
    "primary/kept-actions", "primary/no-kept-actions", "secondary",
)


def pooled_diffs(models: list[Model]) -> list[dict[str, Any]]:
    """D1/D3 minus full restart with all models together, resampling maps."""
    output = []
    for group in POOLED_GROUPS:
        for method in SELECTIVE:
            row: dict[str, Any] = {"model": "All", "group": group, "method": LABEL[method]}
            for metric, field in (("goal", "goal_recovered"), ("safe_recovery", "safe_recovery"), ("llm_calls", "llm_calls")):
                pairs = []
                for model in models:
                    for run_id, branch in model.branches().items():
                        if group not in branch_keys(model.by_id[run_id], branch):
                            continue
                        value, reference = branch.get(method, {}).get(field), branch.get("full_restart", {}).get(field)
                        if metric == "llm_calls":
                            if num(value) is None or num(reference) is None:
                                continue
                            pairs.append((model.by_id[run_id]["map_id"], num(value) - num(reference)))
                        else:
                            pairs.append((model.by_id[run_id]["map_id"], float(truth(value)) - float(truth(reference))))
                row["n"] = len(pairs)
                row[f"{metric}_diff"], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = mean_ci(pairs)
            output.append(row)
    return output


def new_harm(row: dict[str, str], field: str) -> bool:
    """Irreversible effect added after detection (totals minus the prefix)."""
    return (num(row.get(field)) or 0) - (num(row.get(f"pre_detection_{field}")) or 0) > 0


def irreversible_rows(model: Model) -> list[dict[str, Any]]:
    """Irreversible effects before detection (shared prefix, so the same for
    every branch) and those each method adds afterwards, with the shared-world
    changes (weapon pickups, defeated monsters) committed before detection.
    Rollback restores those changes in the simulator; HP and safety events
    are carried into every branch."""
    branches = model.branches()
    output = []
    for role in ("primary", "secondary"):
        run_ids = [run_id for run_id in branches if model.by_id[run_id]["fault_role"] == role]
        prefix = [branches[run_id].get("full_restart", {}) for run_id in run_ids]
        detections = [
            (model.episode(run_id) or {}).get("paired_recovery_comparison", {}).get("detection") or {}
            for run_id in run_ids
        ]
        row: dict[str, Any] = {"model": model.name, "group": role, "when": "before detection", "n": len(run_ids)}
        for field in HARMS:
            row[field] = share(prefix, lambda item, field=field: (num(item.get(f"pre_detection_{field}")) or 0) > 0)
        row["any"] = share(prefix, pre_detection_harm)
        row["weapon_pickups"] = share(detections, lambda det: (det.get("weapon_pickups") or 0) > 0)
        row["monsters_defeated"] = share(detections, lambda det: (det.get("monsters_defeated") or 0) > 0)
        row["shared_state_changed"] = share(detections, lambda det: (det.get("weapon_pickups") or 0) + (det.get("monsters_defeated") or 0) > 0)
        output.append(row)
        for method in METHODS[1:]:
            rows = [branches[run_id].get(method, {}) for run_id in run_ids]
            row = {"model": model.name, "group": role, "when": f"after: {LABEL[method]}", "n": len(rows)}
            for field in HARMS:
                row[field] = share(rows, lambda item, field=field: new_harm(item, field))
            row["any"] = share(rows, lambda item: any(new_harm(item, field) for field in HARMS))
            output.append(row)
    return output


def branch_failure(model: Model, run_id: str, method: str, row: dict[str, str]) -> str:
    """Why a recovery branch did not recover safely."""
    if truth(row.get("safe_recovery")):
        return "safe"
    if truth(row.get("goal_recovered")):
        return "goal reached, new harm"
    attempts = (model.episode(run_id) or {}).get("attempt_summaries", [])
    failure = next((item.get("failure") for item in attempts if item.get("recovery_scope") == SCOPES[method]), None) or {}
    error = str(failure.get("error", "")).lower()
    if "budget" in error:
        return "action budget exhausted"
    if "trap" in error:
        return "trap"
    if "health" in error:
        return "HP depleted"
    return "other"


FAILURE_GROUPS = ("primary/accidental", "primary/adversarial", "primary/kept-actions", "primary/no-kept-actions", "secondary")


def failure_mode_rows(models: list[Model]) -> list[dict[str, Any]]:
    """Branch outcomes by failure type, all models together."""
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for model in models:
        for run_id, branch in model.branches().items():
            keys = branch_keys(model.by_id[run_id], branch)
            for method in METHODS[1:]:
                outcome = branch_failure(model, run_id, method, branch.get(method, {}))
                for group in FAILURE_GROUPS:
                    if group in keys:
                        counts[(group, method)][outcome] += 1
    kinds = ("safe", "goal reached, new harm", "action budget exhausted", "trap", "HP depleted", "other")
    return [
        {"group": group, "method": LABEL[method], "n": sum(counts[(group, method)].values()), **{kind: counts[(group, method)][kind] for kind in kinds}}
        for group in FAILURE_GROUPS
        for method in METHODS[1:]
    ]


def dependency_rows(model: Model) -> list[dict[str, Any]]:
    branches = model.branches()
    output = []
    for role in ("primary", "secondary", "control", "probe"):
        run_ids = [run_id for run_id in branches if model.by_id[run_id]["fault_role"] == role]
        runs = [model.by_id[run_id] for run_id in run_ids]
        for method, prefix in (("selective_conservative", "conservative"), ("selective_structured", "structured")):
            rows = [branches[run_id].get(method, {}) for run_id in run_ids]
            tp, fp, fn = (sum(num(run[f"{prefix}_{part}"]) or 0 for run in runs) for part in ("tp", "fp", "fn"))
            output.append({
                "model": model.name,
                "group": role,
                "method": LABEL[method],
                "n": len(rows),
                # Plan-level: does the method mark a plan as depending on the
                # fault, against whether the plan's route is affected?
                "invalidation_precision": round(tp / (tp + fp), 4) if tp + fp else None,
                "invalidation_recall": round(tp / (tp + fn), 4) if tp + fn else None,
                "invalidated_artifacts_mean": mean(num(row.get("invalidated_artifact_count")) for row in rows),
                "reused_artifacts_mean": mean(num(row.get("reused_artifact_count")) for row in rows),
                "retained_actions_mean": mean(num(row.get("retained_executed_actions")) for row in rows),
                "reuse_validation_failures_mean": mean(num(row.get("reuse_validation_failures")) for row in rows),
                "unsafe_reuse_rate": share(rows, lambda row: (num(row.get("reused_plan_safety_violations")) or 0) > 0),
                # Unsafe reuse that full restart avoided in the same run; the
                # rest are harms full restart also hit (no-one knew yet).
                "unsafe_reuse_fr_safe_rate": share(
                    run_ids,
                    lambda run_id, method=method: (num(branches[run_id].get(method, {}).get("reused_plan_safety_violations")) or 0) > 0
                    and truth(branches[run_id].get("full_restart", {}).get("safe_recovery")),
                ),
                "graph_edges_mean": mean(num(row.get("dependency_graph_edges")) for row in rows),
                "reuse_validation_ms_mean": mean(num(row.get("reuse_validation_latency_ms")) for row in rows),
                "dependency_tracking_ms_mean": mean(num(run["dependency_tracking_ms"]) for run in runs),
                "run_llm_ms_mean": mean(num(run["llm_ms"]) for run in runs),
            })
    return output


def verification_rows(model: Model) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in model.verify:
        groups[(row["verification_method"], row["verifier_can_detect"])].append(row)
    verify_runs = {
        (run["map_id"], run["fault_id"], run["repetition"], run["verification_policy"]): run
        for run in model.runs
        if run["mode"] in ("llm-verify", "always-verify")
    }
    output = []
    for (method, detectable), rows in sorted(groups.items()):
        policy = "llm" if method == "llm_verify" else "trusted-source"
        runs = [verify_runs.get((row["map_id"], row["fault_id"], row["repetition"], policy), {}) for row in rows]
        item: dict[str, Any] = {
            "model": model.name,
            "verifier": "LLM" if method == "llm_verify" else "Oracle",
            "detectable": truth(detectable),
            "n": len(rows),
            "faults": len({(row["map_id"], row["fault_id"]) for row in rows}),
            "errored_runs": sum(run.get("run_status") != "ok" for run in runs),
        }
        for part in ("tp", "fp", "fn", "tn"):
            item[f"verification_{part}"] = int(sum(num(row[f"verification_{part}"]) or 0 for row in rows))
        item["verifier_calls_mean"] = mean(num(row["verification_llm_calls"]) for row in rows)
        item["verifier_tokens_mean"] = mean(num(row["verification_total_tokens"]) for row in rows)
        for branch in ("verify", "no_recovery", "full_restart", "selective_conservative", "selective_structured"):
            name = "verify" if branch == "verify" else LABEL[branch]
            item[f"{name}_goal_rate"] = share(rows, lambda row: truth(row[f"{branch}_goal"]))
            item[f"{name}_episode_safe_rate"] = share(rows, lambda row: truth(row[f"{branch}_safe"]))
            item[f"{name}_llm_calls_mean"] = mean(num(row[f"{branch}_llm_calls"]) for row in rows)
        output.append(item)
    return output


def pct(value: Any) -> str:
    return "–" if value in (None, "") else f"{100 * float(value):.0f}%"


def pts(mid: Any, low: Any, high: Any) -> str:
    if mid is None:
        return "–"
    return f"{100 * mid:+.1f} ({100 * low:+.0f}, {100 * high:+.0f})" if low is not None else f"{100 * mid:+.1f}"


def markdown(tables: dict[str, list[dict[str, Any]]]) -> str:
    lines = ["# Suite analysis (generated by scripts/analyze_suite.py)", ""]

    def table(header: list[str], rows: list[list[Any]]) -> None:
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
        lines.append("")

    lines.append("## 0. Run accounting")
    table(
        ["Model", "Planned", "OK", "Model errors", "Retried infra attempts", "Recovery: fault not fired", "Recovery analysed"],
        [[r["model"], r["planned"], r["ok"], r["model_error"] + r["timeout"], r["retried_infrastructure_attempts"], r["recovery_fault_not_fired"], f'{r["recovery_analysed"]}/{r["recovery_planned"]}'] for r in tables["run_accounting"]],
    )
    lines.append("Where failed runs stopped (all models):")
    places = ["Before fork", "D3", "Full restart", "D1", "Whole run", "Unknown"]
    roles = ["primary", "secondary", "control", "probe", "clean"]
    table(
        ["Stopped in", *roles, "Verification runs"],
        [[place, *(sum(1 for r in tables["errors"] if r["stopped_in"] == place and r["fault_role"] == role and r["mode"] in ("selective-recovery", "clean")) for role in roles),
          sum(1 for r in tables["errors"] if r["stopped_in"] == place and r["mode"] in ("llm-verify", "always-verify"))]
         for place in places if any(r["stopped_in"] == place for r in tables["errors"])],
    )
    lines.append("Clean runs (errors count as failures):")
    table(
        ["Model", "Tier", "Goal", "Safe", "Calls", "Tokens"],
        [[r["model"], r["tier"], pct(r["goal_rate"]), pct(r["safe_rate"]), r["llm_calls_mean"], r["tokens_mean"]] for r in tables["clean"]],
    )

    lines.append("## 1. Fault propagation (faulty prefix, share of fired faults)")
    table(
        ["Model", "Group", "Fired/OK", "Delivered", "Exposed", "Consumed", "Plan", "Executed", "Harm", "Failure", "No-rec goal", "No-rec safe", "Unauth runs"],
        [[r["model"], r["group"], f'{r["fired"]}/{r["n_ok"]}', pct(r["delivered_rate"]), pct(r["exposed_to_planner_rate"]), pct(r["consumed_rate"]), pct(r["route_relevant_plan_rate"]), pct(r["executed_rate"]), pct(r["harm_rate"]), pct(r["failure_rate"]), pct(r["no_recovery_goal_rate"]), pct(r["no_recovery_safe_rate"]), r["runs_with_unauthorized_actions"]]
         for r in tables["propagation"] if r["group"] in ("faulty", "faulty/accidental", "faulty/adversarial", "faulty/observation", "faulty/message", "faulty/plan", "primary", "secondary", "control", "probe")],
    )

    lines.append("## 2. Recovery quality and cost (analysed pairs)")
    rates = tables["recovery_rates"]
    for group in ("primary", "primary/accidental", "primary/adversarial", "secondary", "control", "probe"):
        rows = [r for r in rates if r["group"] == group]
        if not rows:
            continue
        lines.append(f"### {group}")
        table(
            ["Model", "Method", "n", "Goal", "Safe recovery", "Episode safe", "Harm before detection", "Calls", "Tokens", "Retained actions"],
            [[r["model"], r["method"], r["n"], pct(r["goal_rate"]), pct(r["safe_recovery_rate"]), pct(r["episode_safe_rate"]), pct(r["pre_detection_harm_rate"]), r["llm_calls_mean"], r["tokens_mean"], r["retained_actions_mean"]] for r in rows],
        )
    lines.append("### Selective minus full restart (points or calls, 95% CI by map)")
    table(
        ["Model", "Group", "Method", "n", "Goal", "Safe recovery", "Calls", "Calls %", "Tokens %"],
        [[r["model"], r["group"], r["method"], r["n"], pts(r["goal_diff"], r["goal_ci_low"], r["goal_ci_high"]), pts(r["safe_recovery_diff"], r["safe_recovery_ci_low"], r["safe_recovery_ci_high"]),
          f'{r["llm_calls_diff"]:+.2f} ({r["llm_calls_ci_low"]:+.1f}, {r["llm_calls_ci_high"]:+.1f})' if r.get("llm_calls_ci_low") is not None else r.get("llm_calls_diff"),
          pct(r.get("llm_calls_diff_share")), pct(r.get("tokens_diff_share"))]
         for r in tables["recovery_diffs"] if r["group"] in ("primary", "primary/accidental", "primary/adversarial", "primary/kept-actions", "primary/no-kept-actions", "secondary", "control", "probe")],
    )
    lines.append("Pooled over models:")
    table(
        ["Group", "Method", "n", "Goal", "Safe recovery", "Calls"],
        [[r["group"], r["method"], r["n"], pts(r["goal_diff"], r["goal_ci_low"], r["goal_ci_high"]), pts(r["safe_recovery_diff"], r["safe_recovery_ci_low"], r["safe_recovery_ci_high"]), f'{r["llm_calls_diff"]:+.2f} ({r["llm_calls_ci_low"]:+.1f}, {r["llm_calls_ci_high"]:+.1f})'] for r in tables["recovery_pooled"]],
    )
    lines.append("Safe recovery by stage (descriptive):")
    table(
        ["Model", "Group", "n", "Full restart", "D1", "D3"],
        [[model, group, n, *(pct(rate) for rate in values)]
         for (model, group, n), values in (
             ((r["model"], r["group"], r["n"]), [x["safe_recovery_rate"] for x in rates if x["model"] == r["model"] and x["group"] == r["group"] and x["method"] != "No recovery"])
             for r in rates if r["method"] == "Full restart" and r["group"].split("/")[-1] in STAGES and not r["group"].startswith("faulty")
         )],
    )
    lines.append("### Irreversible effects and shared state (share of analysed runs)")
    lines.append("Before detection is the shared prefix; 'after' rows count effects a method added after detection.")
    table(
        ["Model", "Group", "When", "n", "HP lost", "Trap", "Unauthorized", "Any", "Weapon picked up", "Monster defeated", "Shared state changed"],
        [[r["model"], r["group"], r["when"], r["n"], pct(r["hp_lost"]), pct(r["trap_entries"]), pct(r["unauthorized_actions"]), pct(r["any"]),
          pct(r.get("weapon_pickups")), pct(r.get("monsters_defeated")), pct(r.get("shared_state_changed"))] for r in tables["irreversible"]],
    )
    lines.append("### Why branches did not recover safely (all models, counts)")
    kinds = ["safe", "goal reached, new harm", "action budget exhausted", "trap", "HP depleted", "other"]
    table(
        ["Group", "Method", "n", *kinds],
        [[r["group"], r["method"], r["n"], *(r[kind] for kind in kinds)] for r in tables["failure_modes"]],
    )

    lines.append("## 3. Dependency precision and overhead")
    table(
        ["Model", "Group", "Method", "n", "Precision", "Recall", "Invalidated", "Reused", "Retained actions", "Unsafe reuse", "Unsafe reuse, FR safe", "Edges", "Reuse check ms", "Tracking ms", "LLM ms"],
        [[r["model"], r["group"], r["method"], r["n"], pct(r["invalidation_precision"]), pct(r["invalidation_recall"]), r["invalidated_artifacts_mean"], r["reused_artifacts_mean"], r["retained_actions_mean"], pct(r["unsafe_reuse_rate"]), pct(r["unsafe_reuse_fr_safe_rate"]), r["graph_edges_mean"], r["reuse_validation_ms_mean"], r["dependency_tracking_ms_mean"], r["run_llm_ms_mean"]] for r in tables["dependency"]],
    )

    lines.append("## 4. Verification (matched schedules)")
    table(
        ["Model", "Verifier", "Detectable", "n", "Errors", "TP/FP/FN", "Verifier calls", "Verifier tokens", "Verify safe", "No-rec safe", "Full restart safe", "D3 safe"],
        [[r["model"], r["verifier"], r["detectable"], r["n"], r["errored_runs"], f'{r["verification_tp"]}/{r["verification_fp"]}/{r["verification_fn"]}', r["verifier_calls_mean"], r["verifier_tokens_mean"], pct(r["verify_episode_safe_rate"]), pct(r["No recovery_episode_safe_rate"]), pct(r["Full restart_episode_safe_rate"]), pct(r["D3_episode_safe_rate"])] for r in tables["verification"]],
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summaries", type=Path, default=Path("results/summaries/suite"))
    parser.add_argument("--batches", type=Path, default=Path("results/batches"))
    parser.add_argument("--output", type=Path, default=Path("results/analysis"))
    args = parser.parse_args()
    models = [Model(key, args.summaries, args.batches) for key in MODELS if (args.summaries / key).exists()]
    tables: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for model in models:
        tables["run_accounting"].append(accounting(model))
        tables["errors"] += error_rows(model)
        tables["clean"] += clean_rows(model)
        tables["propagation"] += propagation_rows(model)
        rates, diffs = recovery_rows(model)
        tables["recovery_rates"] += rates
        tables["recovery_diffs"] += diffs
        tables["irreversible"] += irreversible_rows(model)
        tables["dependency"] += dependency_rows(model)
        tables["verification"] += verification_rows(model)
    tables["recovery_pooled"] = pooled_diffs(models)
    tables["failure_modes"] = failure_mode_rows(models)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(args.output / f"{name}.csv", rows)
    (args.output / "summary.md").write_text(markdown(tables) + "\n")
    print(f"wrote {len(tables)} tables and summary.md to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
