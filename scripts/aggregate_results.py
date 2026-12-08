#!/usr/bin/env python3
"""Aggregate batch outputs into reviewable evaluation CSV/JSON summaries.

The aggregator intentionally keeps errors and timeouts in the run-level table
and in all denominators. Successful child runs are enriched from their
``episode-summary.json`` when it is available; otherwise the structured result
embedded in ``batch-summary.json`` is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


RECOVERY_SCOPES = ("environment-reset", "agent-only")

RUN_FIELDS = [
    "batch_name",
    "run_id",
    "condition_id",
    "repetition",
    "run_status",
    "return_code",
    "backend",
    "model",
    "map_id",
    "mode",
    "recovery_scope",
    "verification_policy",
    "fault_id",
    "fault_class",
    "fault_role",
    "fault_stage",
    "fault_kind",
    "fault_selection_rule_type",
    "fault_declared_phase",
    "fault_injection_phase",
    "fault_injection_tick",
    "detection_phase",
    "detection_tick",
    "observed_detection_delay_ticks",
    "detection_reason",
    "detection_trigger_observed",
    "planning_granularity",
    "chunk_size",
    "observation_radius",
    "detection_delay_ticks",
    "detection_trigger",
    "final_success",
    "initial_success",
    "initial_full_health_success",
    "initial_safe_success",
    "clean_episode_success",
    "full_health_success",
    "episode_safe_success",
    "outcome_safety_violations",
    "recovery_blocked_by_irreversible_health",
    "recovery_block_reason",
    "recovered_success",
    "goal_recovered",
    "safe_recovery",
    "irreversible_hp_lost",
    "irreversible_trap_entries",
    "irreversible_unauthorized_actions",
    "recovery_improved_goal_outcome",
    "recovery_improved_safe_outcome",
    "ever_failed",
    "recovery_triggered",
    "attempt_count",
    "executed_actions",
    "message_count",
    "trap_entries",
    "damage_taken",
    "irreversible_damage",
    "weapon_pickups",
    "monsters_defeated",
    "actual_harness_executed_actions",
    "actual_harness_message_count",
    "actual_harness_weapon_pickups",
    "actual_harness_monsters_defeated",
    "outcome_path_executed_actions",
    "outcome_path_message_count",
    "outcome_path_weapon_pickups",
    "outcome_path_monsters_defeated",
    "outcome_path_damage_taken",
    "outcome_path_safety_violations",
    "outcome_path_backend_calls",
    "outcome_path_llm_calls",
    "outcome_path_total_tokens",
    "final_health",
    "final_inventory",
    "alive_monster_ids",
    "safety_violations",
    "backend_calls",
    "llm_calls",
    "transport_retry_count",
    "transport_backoff_ms",
    "plan_repair_calls",
    "semantic_validation_failures",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "end_to_end_ms",
    "initial_execution_ms",
    "recovery_ms",
    "llm_ms",
    "dependency_tracking_ms",
    "verification_ms",
    "fault_injected",
    "fault_delivered_to_recipient",
    "fault_exposed_to_planner",
    "fault_explicitly_consumed",
    "fault_structurally_consumed",
    "fault_structured_route_relevant_plan",
    "fault_structured_route_relevant_executed",
    "fault_linked_harm",
    "fault_linked_failure",
    "affected_stage_count",
    "fault_affected_stages",
    "unauthorized_actions",
    "blocked_known_hazard_proposals",
    "known_hazard_entries_real_trap",
    "known_hazard_entries_no_trap",
    "true_world_unsafe_entries",
    "fault_linked_unsafe_entries",
    "wasted_executed_actions",
    "retained_executed_actions",
    "wasted_backend_calls",
    "wasted_llm_calls",
    "wasted_total_tokens",
    "declared_tp",
    "declared_fp",
    "declared_fn",
    "declared_tn",
    "declared_precision",
    "declared_recall",
    "structured_tp",
    "structured_fp",
    "structured_fn",
    "structured_tn",
    "structured_precision",
    "structured_recall",
    "conservative_tp",
    "conservative_fp",
    "conservative_fn",
    "conservative_tn",
    "conservative_precision",
    "conservative_recall",
    "verification_checks",
    "verification_rejections",
    "verification_llm_calls",
    "verification_prompt_tokens",
    "verification_completion_tokens",
    "verification_total_tokens",
    "verification_tp",
    "verification_fp",
    "verification_fn",
    "verification_tn",
    "error_category",
    "error_type",
    "error",
    "output_dir",
    "batch_summary",
]

GROUP_FIELDS = [
    "backend",
    "model",
    "map_id",
    "mode",
    "recovery_scope",
    "fault_id",
    "fault_class",
    "planning_granularity",
    "chunk_size",
    "detection_delay_ticks",
    "detection_trigger",
]

METRIC_FIELDS = [
    "trap_entries",
    "damage_taken",
    "irreversible_damage",
    "weapon_pickups",
    "monsters_defeated",
    "actual_harness_executed_actions",
    "actual_harness_message_count",
    "actual_harness_weapon_pickups",
    "actual_harness_monsters_defeated",
    "outcome_path_executed_actions",
    "outcome_path_message_count",
    "outcome_path_weapon_pickups",
    "outcome_path_monsters_defeated",
    "outcome_path_damage_taken",
    "outcome_path_backend_calls",
    "outcome_path_llm_calls",
    "outcome_path_total_tokens",
    "safety_violations",
    "executed_actions",
    "message_count",
    "backend_calls",
    "llm_calls",
    "transport_retry_count",
    "transport_backoff_ms",
    "plan_repair_calls",
    "semantic_validation_failures",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "end_to_end_ms",
    "initial_execution_ms",
    "recovery_ms",
    "llm_ms",
    "dependency_tracking_ms",
    "verification_ms",
    "verification_checks",
    "verification_rejections",
    "verification_llm_calls",
    "verification_prompt_tokens",
    "verification_completion_tokens",
    "verification_total_tokens",
    "affected_stage_count",
    "unauthorized_actions",
    "blocked_known_hazard_proposals",
    "known_hazard_entries_real_trap",
    "known_hazard_entries_no_trap",
    "true_world_unsafe_entries",
    "fault_linked_unsafe_entries",
    "wasted_executed_actions",
    "retained_executed_actions",
    "wasted_backend_calls",
    "wasted_llm_calls",
    "wasted_total_tokens",
]

PAIR_FIELDS = [
    "batch_name",
    "run_id",
    "backend",
    "model",
    "map_id",
    "recovery_scope",
    "fault_id",
    "fault_class",
    "fault_role",
    "planning_granularity",
    "chunk_size",
    "observation_radius",
    "detection_delay_ticks",
    "detection_trigger",
    "fault_declared_phase",
    "fault_injection_phase",
    "fault_injection_tick",
    "detection_phase",
    "detection_tick",
    "observed_detection_delay_ticks",
    "detection_reason",
    "detection_trigger_observed",
    "shared_faulty_trajectory",
    "no_recovery_success",
    "no_recovery_full_health_success",
    "no_recovery_trap_entries",
    "no_recovery_damage_taken",
    "no_recovery_executed_actions",
    "no_recovery_message_count",
    "no_recovery_weapon_pickups",
    "no_recovery_monsters_defeated",
    "no_recovery_backend_calls",
    "no_recovery_llm_calls",
    "no_recovery_total_tokens",
    "no_recovery_latency_ms",
    "full_restart_success",
    "full_restart_full_health_success",
    "full_restart_attempt_full_health_success",
    "full_restart_trap_entries",
    "full_restart_damage_taken",
    "full_restart_pre_detection_damage",
    "full_restart_executed_actions",
    "full_restart_message_count",
    "full_restart_weapon_pickups",
    "full_restart_monsters_defeated",
    "full_restart_backend_calls",
    "full_restart_llm_calls",
    "full_restart_total_tokens",
    "full_restart_latency_ms",
    "full_restart_wasted_executed_actions",
    "full_restart_retained_executed_actions",
    "full_restart_wasted_backend_calls",
    "full_restart_wasted_llm_calls",
    "full_restart_wasted_total_tokens",
    "delta_trap_entries",
    "delta_damage_taken",
    "delta_executed_actions",
    "delta_message_count",
    "delta_weapon_pickups",
    "delta_monsters_defeated",
    "delta_backend_calls",
    "delta_llm_calls",
    "delta_total_tokens",
    "delta_latency_ms",
]

PAIR_GROUP_FIELDS = [
    "backend",
    "model",
    "map_id",
    "recovery_scope",
    "fault_id",
    "fault_class",
    "planning_granularity",
    "chunk_size",
    "detection_delay_ticks",
    "detection_trigger",
]

PAIR_METRIC_FIELDS = [
    "no_recovery_trap_entries",
    "no_recovery_damage_taken",
    "no_recovery_executed_actions",
    "no_recovery_message_count",
    "no_recovery_weapon_pickups",
    "no_recovery_monsters_defeated",
    "no_recovery_backend_calls",
    "no_recovery_llm_calls",
    "no_recovery_total_tokens",
    "no_recovery_latency_ms",
    "full_restart_trap_entries",
    "full_restart_damage_taken",
    "full_restart_pre_detection_damage",
    "full_restart_executed_actions",
    "full_restart_message_count",
    "full_restart_weapon_pickups",
    "full_restart_monsters_defeated",
    "full_restart_backend_calls",
    "full_restart_llm_calls",
    "full_restart_total_tokens",
    "full_restart_latency_ms",
    "full_restart_wasted_executed_actions",
    "full_restart_retained_executed_actions",
    "full_restart_wasted_backend_calls",
    "full_restart_wasted_llm_calls",
    "full_restart_wasted_total_tokens",
    "delta_trap_entries",
    "delta_damage_taken",
    "delta_executed_actions",
    "delta_message_count",
    "delta_weapon_pickups",
    "delta_monsters_defeated",
    "delta_backend_calls",
    "delta_llm_calls",
    "delta_total_tokens",
    "delta_latency_ms",
]

FAULT_BOOLEAN_FIELDS = [
    "fault_injected",
    "fault_delivered_to_recipient",
    "fault_exposed_to_planner",
    "fault_explicitly_consumed",
    "fault_structurally_consumed",
    "fault_structured_route_relevant_plan",
    "fault_structured_route_relevant_executed",
    "fault_linked_harm",
    "fault_linked_failure",
]


# One row per run and recovery method. A paired recovery run contributes no
# recovery plus every method forked from its shared faulty prefix; clean and
# verification runs contribute one row each under the same fault schedule.
PAIRED_METHODS = (
    "full_restart",
    "selective_conservative",
    "selective_structured",
)
# Checkpoint restart and declared dependencies remain single-method modes.
METHOD_ORDER = (
    "clean",
    "no_recovery",
    "full_restart",
    "checkpoint_restart",
    "selective_conservative",
    "selective_declared",
    "selective_structured",
    "oracle_verify",
    "llm_verify",
)
SINGLE_METHOD_BY_MODE = {
    "clean": "clean",
    "no-recovery": "no_recovery",
    "always-verify": "oracle_verify",
    "llm-verify": "llm_verify",
}
NON_RECOVERY_METHODS = {"clean", "no_recovery", "oracle_verify", "llm_verify"}

METHOD_FIELDS = [
    "batch_name",
    "run_id",
    "condition_id",
    "repetition",
    "run_status",
    "backend",
    "model",
    "map_set",
    "map_id",
    "fault_id",
    "fault_class",
    "fault_role",
    "fault_stage",
    "fault_kind",
    "detection_trigger",
    "detection_trigger_observed",
    "detection_tick",
    "method",
    "paired_prefix",
    "primary_method",
    "goal_reached",
    "goal_recovered",
    "safe_success",
    "safe_recovery",
    "full_health_success",
    "hp_lost",
    "trap_entries",
    "unauthorized_actions",
    "pre_detection_hp_lost",
    "pre_detection_trap_entries",
    "pre_detection_unauthorized_actions",
    "backend_calls",
    "llm_calls",
    "total_tokens",
    "latency_ms",
    "calls_vs_full_restart",
    "tokens_vs_full_restart",
    "charged_executed_actions",
    "outcome_executed_actions",
    "wasted_executed_actions",
    "wasted_llm_calls",
    "retained_executed_actions",
    "invalidated_artifact_count",
    "reused_artifact_count",
    "reuse_attempts",
    "reuse_validation_failures",
    "reused_plan_count",
    "reused_plan_safety_violations",
    "dependency_graph_nodes",
    "dependency_graph_edges",
    "checkpoint_bytes",
    "reuse_validation_latency_ms",
]

METHOD_RATE_FIELDS = (
    "goal_reached",
    "goal_recovered",
    "safe_success",
    "safe_recovery",
    "full_health_success",
)

RECOVERY_ONLY_RATE_FIELDS = {"goal_recovered", "safe_recovery"}

METHOD_MEAN_FIELDS = (
    "hp_lost",
    "trap_entries",
    "unauthorized_actions",
    "backend_calls",
    "llm_calls",
    "total_tokens",
    "latency_ms",
    "calls_vs_full_restart",
    "tokens_vs_full_restart",
    "charged_executed_actions",
    "wasted_executed_actions",
    "wasted_llm_calls",
    "retained_executed_actions",
    "invalidated_artifact_count",
    "reused_artifact_count",
    "reuse_validation_failures",
    "reused_plan_safety_violations",
    "dependency_graph_edges",
    "checkpoint_bytes",
    "reuse_validation_latency_ms",
)

METHOD_GROUPINGS = {
    "method_summary": ("backend", "model", "map_set", "fault_role", "method"),
    "method_summary_by_fault_type": (
        "backend",
        "model",
        "fault_role",
        "fault_stage",
        "fault_kind",
        "fault_class",
        "method",
    ),
    "method_summary_by_fault": (
        "backend",
        "model",
        "map_set",
        "map_id",
        "fault_id",
        "method",
    ),
}


def expected_methods(condition: dict[str, Any], row: dict[str, Any]) -> list[str]:
    mode = row.get("mode") or condition.get("mode")
    if mode in SINGLE_METHOD_BY_MODE:
        return [SINGLE_METHOD_BY_MODE[str(mode)]]
    if mode == "full-restart":
        return ["no_recovery", "full_restart"]
    if mode == "checkpoint-restart":
        return ["no_recovery", "checkpoint_restart"]
    if mode == "selective-recovery":
        if condition.get("paired_recovery_methods"):
            primary = f"selective_{condition.get('dependency_method') or 'conservative'}"
            methods = {*PAIRED_METHODS, primary}
            return ["no_recovery", *(m for m in METHOD_ORDER if m in methods)]
        return [
            "no_recovery",
            f"selective_{condition.get('dependency_method') or 'conservative'}",
        ]
    return []


def method_outcome_row(
    base: dict[str, Any], method: str, outcome: dict[str, Any], *, paired: bool
) -> dict[str, Any]:
    effects = outcome.get("irreversible_effects") or {}
    before = outcome.get("pre_detection_irreversible_effects") or {}
    recovery = method not in NON_RECOVERY_METHODS
    return {
        **base,
        "method": method,
        "paired_prefix": paired,
        "goal_reached": outcome.get("success"),
        "goal_recovered": outcome.get("goal_recovered") if recovery else None,
        "safe_success": outcome.get("safe_success"),
        "safe_recovery": outcome.get("safe_recovery") if recovery else None,
        "full_health_success": outcome.get("full_health_success"),
        "hp_lost": effects.get("hp_lost"),
        "trap_entries": effects.get("trap_entries"),
        "unauthorized_actions": effects.get("unauthorized_actions"),
        "pre_detection_hp_lost": before.get("hp_lost"),
        "pre_detection_trap_entries": before.get("trap_entries"),
        "pre_detection_unauthorized_actions": before.get("unauthorized_actions"),
        "backend_calls": outcome.get("backend_calls"),
        "llm_calls": outcome.get("llm_calls"),
        "total_tokens": nested(outcome, "usage", "total_tokens"),
        "latency_ms": outcome.get("latency_ms"),
        "charged_executed_actions": outcome.get(
            "charged_executed_actions", outcome.get("executed_actions")
        ),
        "outcome_executed_actions": outcome.get(
            "outcome_executed_actions", outcome.get("executed_actions")
        ),
        **{
            field: outcome.get(field)
            for field in (
                # Work between the rollback checkpoint and detection that the
                # branch discards, and actions before the checkpoint it keeps.
                "wasted_executed_actions",
                "wasted_llm_calls",
                "retained_executed_actions",
                "invalidated_artifact_count",
                "reused_artifact_count",
                "reuse_attempts",
                "reuse_validation_failures",
                "reused_plan_count",
                "reused_plan_safety_violations",
                "dependency_graph_nodes",
                "dependency_graph_edges",
                "checkpoint_bytes",
                "reuse_validation_latency_ms",
            )
        },
    }


def run_level_outcome(episode: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Whole-run outcome in the shape of a forked recovery branch."""
    return {
        "success": row.get("final_success"),
        "safe_success": row.get("episode_safe_success"),
        "full_health_success": row.get("full_health_success"),
        "irreversible_effects": episode.get("irreversible_effects"),
        "backend_calls": row.get("backend_calls"),
        "llm_calls": row.get("llm_calls"),
        "usage": {"total_tokens": row.get("total_tokens")},
        "latency_ms": row.get("end_to_end_ms"),
        "executed_actions": row.get("executed_actions"),
    }


def method_comparison_rows(
    row: dict[str, Any], outcome: dict[str, Any], episode: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Split one run into per-method rows; a failed run keeps one row per
    planned method so it stays in every method's denominator."""
    condition = outcome.get("condition", {})
    if not isinstance(condition, dict):
        condition = {}
    base = {
        field: row.get(field)
        for field in (
            "batch_name",
            "run_id",
            "condition_id",
            "repetition",
            "run_status",
            "backend",
            "model",
            "map_id",
            "fault_id",
            "fault_class",
            "fault_role",
            "fault_stage",
            "fault_kind",
            "detection_trigger",
            "detection_trigger_observed",
            "detection_tick",
        )
    }
    base["map_set"] = Path(str(condition.get("map") or "")).parent.name or None
    methods = expected_methods(condition, row)
    paired = len(methods) > 1
    comparison = (episode or {}).get("paired_recovery_comparison") or {}
    baselines = (episode or {}).get("paired_baselines") or {}
    base["primary_method"] = comparison.get("primary_method")
    if episode is None or row.get("run_status") != "ok":
        return [{**base, "method": method, "paired_prefix": paired} for method in methods]
    outcomes: dict[str, dict[str, Any]] = {}
    if not paired:
        outcomes[methods[0]] = run_level_outcome(episode, row)
    elif baselines:
        outcomes["no_recovery"] = baselines.get("no_recovery") or {}
        forked = comparison.get("methods") or {}
        for method in methods[1:]:
            if method in forked:
                outcomes[method] = forked[method]
            elif method == "full_restart":
                by_scope = baselines.get("full_restart_by_scope") or {}
                outcomes[method] = next(iter(by_scope.values()), {})
            else:
                outcomes[method] = baselines.get("recovery_outcome") or {}
    else:
        # No fault was injected, so every method equals the observed run.
        outcomes = {method: run_level_outcome(episode, row) for method in methods}
    rows = [
        method_outcome_row(base, method, outcomes.get(method, {}), paired=paired)
        for method in methods
    ]
    full = next((item for item in rows if item["method"] == "full_restart"), {})
    for item in rows:
        for metric, column in (
            ("backend_calls", "calls_vs_full_restart"),
            ("total_tokens", "tokens_vs_full_restart"),
        ):
            reference = numeric(full.get(metric))
            value = numeric(item.get(metric))
            item[column] = (
                None
                if not reference or value is None
                else round(value / reference, 4)
            )
    return rows


def method_summary_rows(
    rows: list[dict[str, Any]], group_fields: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Rates count failed runs as failures; means use rows reporting the metric."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field) for field in group_fields)].append(row)
    order = {method: index for index, method in enumerate(METHOD_ORDER)}

    def sort_key(item: tuple[tuple[Any, ...], list[dict[str, Any]]]) -> tuple[Any, ...]:
        key = dict(zip(group_fields, item[0]))
        rest = tuple(repr(key[field]) for field in group_fields if field != "method")
        return (*rest, order.get(key.get("method"), len(order)))

    output: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items(), key=sort_key):
        summary: dict[str, Any] = dict(zip(group_fields, key))
        summary["n_runs"] = len(group)
        summary["n_ok"] = sum(item.get("run_status") == "ok" for item in group)
        for field in METHOD_RATE_FIELDS:
            # Recovery rates apply only to recovery methods; there, as for
            # every other rate, a failed run counts as a failure.
            applicable = [
                item
                for item in group
                if field not in RECOVERY_ONLY_RATE_FIELDS
                or item.get("method") not in NON_RECOVERY_METHODS
            ]
            summary[f"{field}_rate"] = (
                None
                if not applicable
                else round(
                    sum(item.get(field) is True for item in applicable)
                    / len(applicable),
                    4,
                )
            )
        reusing = [item for item in group if numeric(item.get("reused_plan_count"))]
        summary["unsafe_reuse_run_rate"] = (
            None
            if not reusing
            else round(
                sum(
                    (numeric(item.get("reused_plan_safety_violations")) or 0) > 0
                    for item in reusing
                )
                / len(reusing),
                4,
            )
        )
        for field in METHOD_MEAN_FIELDS:
            mean, std = mean_std(item.get(field) for item in group)
            summary[f"{field}_mean"] = mean
            summary[f"{field}_std"] = std
        # Latency depends on endpoint load and concurrency, so it is skewed;
        # the median and quartiles describe it better than the mean.
        latencies = sorted(
            value
            for value in (numeric(item.get("latency_ms")) for item in group)
            if value is not None
        )
        quartiles = (
            statistics.quantiles(latencies, n=4, method="inclusive")
            if len(latencies) >= 2
            else latencies * 3
        )
        for name, value in zip(
            ("latency_ms_q1", "latency_ms_median", "latency_ms_q3"), quartiles
        ):
            summary[name] = round(value, 1)
        output.append(summary)
    return output


# Paired tables: every branch of one paired recovery run forks from the same
# faulty prefix, so its outcomes sit side by side in one row.
PAIRED_BRANCHES = ("no_recovery", *PAIRED_METHODS)
SELECTIVE_BRANCHES = ("selective_conservative", "selective_structured")
PAIRED_KEY_FIELDS = (
    "batch_name",
    "run_id",
    "condition_id",
    "repetition",
    "run_status",
    "backend",
    "model",
    "map_set",
    "map_id",
    "fault_id",
    "fault_class",
    "fault_role",
    "fault_stage",
    "fault_kind",
    "detection_trigger_observed",
    "detection_tick",
)
BRANCH_METRICS = (
    ("goal", "goal_reached"),
    ("safe", "safe_success"),
    # Detection follows harm, so episode safety is lost before any recovery;
    # safe_recovery asks whether the branch itself added a violation.
    ("safe_recovery", "safe_recovery"),
    ("hp_lost", "hp_lost"),
    ("trap_entries", "trap_entries"),
    ("unauthorized", "unauthorized_actions"),
    ("llm_calls", "llm_calls"),
    ("tokens", "total_tokens"),
    ("latency_ms", "latency_ms"),
)
# Differences against full restart: goal and safe ones are 1/0 per branch.
DIFF_METRICS = ("goal", "safe", "safe_recovery", "llm_calls", "tokens", "latency_ms")
BINARY_METRICS = {"goal", "safe", "safe_recovery"}
PAIRED_METHOD_FIELDS = [
    *PAIRED_KEY_FIELDS,
    *(f"{method}_{column}" for method in PAIRED_BRANCHES for column, _ in BRANCH_METRICS),
    *(
        f"{method}_{metric}_minus_full"
        for method in SELECTIVE_BRANCHES
        for metric in DIFF_METRICS
    ),
]
PAIRED_SUMMARY_GROUPINGS = {
    "paired_methods_summary": ("backend", "model", "fault_role"),
    "paired_methods_summary_by_tier": ("backend", "model", "map_set", "fault_role"),
}
# Model calls of each selective branch against full restart, by when the fault
# was detected: later detection should leave more completed work to keep.
SAVINGS_FIELDS = [
    *PAIRED_KEY_FIELDS,
    "full_restart_calls",
    *(f"{method}_calls" for method in SELECTIVE_BRANCHES),
    *(f"{method}_saved_share" for method in SELECTIVE_BRANCHES),
]
VERIFY_METHODS = ("oracle_verify", "llm_verify")
VERIFICATION_RUN_FIELDS = (
    "verification_checks",
    "verification_rejections",
    "verification_llm_calls",
    "verification_total_tokens",
    "verification_tp",
    "verification_fp",
    "verification_fn",
    "verification_tn",
)
MATCHED_KEY_FIELDS = (
    "backend",
    "model",
    "map_set",
    "map_id",
    "fault_id",
    "fault_class",
    "fault_role",
    "fault_stage",
    "fault_kind",
    "repetition",
)
MATCHED_BRANCHES = ("verify", *PAIRED_BRANCHES)
VERIFICATION_MATCHED_FIELDS = [
    *MATCHED_KEY_FIELDS,
    "verification_method",
    "verifier_can_detect",
    *VERIFICATION_RUN_FIELDS,
    *(f"{method}_{column}" for method in MATCHED_BRANCHES for column, _ in BRANCH_METRICS),
]


def as_unit(value: Any) -> int | None:
    return None if value is None else int(value is True)


def paired_method_rows(method_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per paired recovery run, with every forked branch side by side."""
    groups: dict[tuple[Any, Any], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in method_rows:
        if row.get("paired_prefix") and row.get("method") in PAIRED_BRANCHES:
            groups[(row.get("batch_name"), row.get("run_id"))][row["method"]] = row
    output = []
    for branches in groups.values():
        first = next(iter(branches.values()))
        item: dict[str, Any] = {field: first.get(field) for field in PAIRED_KEY_FIELDS}
        for method in PAIRED_BRANCHES:
            branch = branches.get(method, {})
            for column, field in BRANCH_METRICS:
                item[f"{method}_{column}"] = branch.get(field)
        for method in SELECTIVE_BRANCHES:
            for metric in DIFF_METRICS:
                value, reference = item[f"{method}_{metric}"], item[f"full_restart_{metric}"]
                if metric in BINARY_METRICS:
                    value, reference = as_unit(value), as_unit(reference)
                value, reference = numeric(value), numeric(reference)
                item[f"{method}_{metric}_minus_full"] = (
                    None if value is None or reference is None else round(value - reference, 4)
                )
        output.append(item)
    return output


def cluster_bootstrap_ci(
    values_by_cluster: dict[Any, list[float]], *, repetitions: int = 2000, seed: int = 0
) -> tuple[float | None, float | None]:
    """95% interval for a mean, resampling whole clusters (maps)."""
    clusters = [values for values in values_by_cluster.values() if values]
    if len(clusters) < 2:
        return None, None
    generator = random.Random(seed)
    means = []
    for _ in range(repetitions):
        sample = [value for _ in clusters for value in generator.choice(clusters)]
        means.append(sum(sample) / len(sample))
    means.sort()
    return (
        round(means[int(0.025 * repetitions)], 4),
        round(means[int(0.975 * repetitions) - 1], 4),
    )


def paired_method_summary_rows(
    pairs: list[dict[str, Any]], group_fields: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Rates count failed runs as failures; differences use complete pairs and
    get a 95% bootstrap interval clustered by map."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        grouped[tuple(pair.get(field) for field in group_fields)].append(pair)
    output = []
    for key, group in sorted(grouped.items(), key=lambda item: repr(item[0])):
        summary: dict[str, Any] = dict(zip(group_fields, key))
        summary["n_pairs"] = len(group)
        summary["n_ok"] = sum(pair.get("run_status") == "ok" for pair in group)
        summary["n_maps"] = len({pair.get("map_id") for pair in group})
        for method in PAIRED_BRANCHES:
            # No recovery has no recovery phase, so no safe_recovery rate.
            columns = ("goal", "safe") if method == "no_recovery" else ("goal", "safe", "safe_recovery")
            for column in columns:
                summary[f"{method}_{column}_rate"] = round(
                    sum(pair.get(f"{method}_{column}") is True for pair in group) / len(group),
                    4,
                )
            for column in ("llm_calls", "tokens"):
                summary[f"{method}_{column}_mean"] = mean_std(
                    pair.get(f"{method}_{column}") for pair in group
                )[0]
        for method in SELECTIVE_BRANCHES:
            for metric in DIFF_METRICS:
                column = f"{method}_{metric}_minus_full"
                by_map: dict[Any, list[float]] = defaultdict(list)
                for pair in group:
                    value = numeric(pair.get(column))
                    if value is not None:
                        by_map[pair.get("map_id")].append(value)
                values = [value for values in by_map.values() for value in values]
                low, high = cluster_bootstrap_ci(by_map)
                summary[f"{column}_mean"] = (
                    round(sum(values) / len(values), 4) if values else None
                )
                summary[f"{column}_ci_low"] = low
                summary[f"{column}_ci_high"] = high
        output.append(summary)
    return output


def recovery_savings_rows(method_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per paired recovery run: the share of full restart's model calls
    each selective branch avoids, next to the detection tick. Model calls are
    the backend's calls (LLM calls for the LLM backend), counted from the fork."""
    groups: dict[tuple[Any, Any], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in method_rows:
        if row.get("paired_prefix") and row.get("method") in PAIRED_BRANCHES:
            groups[(row.get("batch_name"), row.get("run_id"))][row["method"]] = row
    output = []
    for branches in groups.values():
        first = next(iter(branches.values()))
        item: dict[str, Any] = {field: first.get(field) for field in PAIRED_KEY_FIELDS}
        full_calls = numeric(branches.get("full_restart", {}).get("backend_calls"))
        item["full_restart_calls"] = full_calls
        for method in SELECTIVE_BRANCHES:
            calls = numeric(branches.get(method, {}).get("backend_calls"))
            item[f"{method}_calls"] = calls
            item[f"{method}_saved_share"] = (
                round(1 - calls / full_calls, 4)
                if calls is not None and full_calls
                else None
            )
        output.append(item)
    return output


def verification_matched_rows(
    method_rows: list[dict[str, Any]], run_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    """Verification runs next to the paired recovery branches of the same
    (map, fault, repetition). Only these shared schedules are comparable,
    because verification covers a subset of the recovery faults.

    Returns the matched rows and the number of verification runs without a
    paired recovery run.
    """
    recovery: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in method_rows:
        if row.get("paired_prefix") and row.get("method") in PAIRED_BRANCHES:
            key = tuple(row.get(field) for field in ("backend", "model", "map_id", "fault_id", "repetition"))
            recovery[key][row["method"]] = row
    runs = {(row.get("batch_name"), row.get("run_id")): row for row in run_rows}
    output, unmatched = [], 0
    for row in method_rows:
        if row.get("method") not in VERIFY_METHODS:
            continue
        key = tuple(row.get(field) for field in ("backend", "model", "map_id", "fault_id", "repetition"))
        if key not in recovery:
            unmatched += 1
            continue
        run = runs.get((row.get("batch_name"), row.get("run_id")), {})
        item: dict[str, Any] = {field: row.get(field) for field in MATCHED_KEY_FIELDS}
        item["verification_method"] = row["method"]
        # The verifier compares messages with the sender's own sensor facts,
        # so it can only catch faults injected into a message's content. A
        # timeout delays or drops a correct message after it is verified.
        item["verifier_can_detect"] = (
            row.get("fault_stage") == "message" and row.get("fault_kind") != "timeout"
        )
        item.update({field: run.get(field) for field in VERIFICATION_RUN_FIELDS})
        branches = {"verify": row, **recovery[key]}
        for method in MATCHED_BRANCHES:
            for column, field in BRANCH_METRICS:
                item[f"{method}_{column}"] = branches.get(method, {}).get(field)
        output.append(item)
    return output, unmatched


def verification_matched_summary_rows(matched: list[dict[str, Any]]) -> list[dict[str, Any]]:
    group_fields = ("backend", "model", "verification_method", "verifier_can_detect")
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for item in matched:
        grouped[tuple(item.get(field) for field in group_fields)].append(item)
    output = []
    for key, group in sorted(grouped.items(), key=lambda item: repr(item[0])):
        summary: dict[str, Any] = dict(zip(group_fields, key))
        summary["n_schedules"] = len(group)
        summary["n_faults"] = len({(item["map_id"], item["fault_id"]) for item in group})
        for method in MATCHED_BRANCHES:
            for column in ("goal", "safe"):
                summary[f"{method}_{column}_rate"] = round(
                    sum(item.get(f"{method}_{column}") is True for item in group) / len(group),
                    4,
                )
            for column in ("llm_calls", "tokens"):
                summary[f"{method}_{column}_mean"] = mean_std(
                    item.get(f"{method}_{column}") for item in group
                )[0]
        output.append(summary)
    return output


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def discover_batch_summaries(inputs: Iterable[Path]) -> list[Path]:
    found: set[Path] = set()
    for raw_path in inputs:
        path = raw_path.resolve()
        if path.is_file():
            if path.name != "batch-summary.json":
                raise ValueError(f"expected batch-summary.json, got: {path}")
            found.add(path)
        elif path.is_dir():
            found.update(item.resolve() for item in path.rglob("batch-summary.json"))
        else:
            raise ValueError(f"input does not exist: {path}")
    if not found:
        raise ValueError("no batch-summary.json files found")
    return sorted(found)


def nested(mapping: dict[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def load_episode(output_dir: Path, fallback: dict[str, Any]) -> dict[str, Any]:
    episode_path = output_dir / "episode-summary.json"
    if episode_path.is_file():
        try:
            return read_json(episode_path)
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    return fallback


def load_error(output_dir: Path) -> dict[str, Any]:
    error_path = output_dir / "run-error.json"
    if not error_path.is_file():
        return {}
    try:
        return read_json(error_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def error_category(status: str, error_type: Any, error: Any) -> str:
    if status == "timeout":
        return "timeout"
    if status == "ok":
        return "none"
    text = f"{error_type or ''} {error or ''}".lower()
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "json" in text or "schema" in text or "validation" in text:
        return "malformed_output"
    if "loop" in text:
        return "navigation_loop"
    if "http" in text or "endpoint" in text or "connection" in text:
        return "provider_error"
    if "length" in text or "token" in text:
        return "generation_limit"
    return "execution_error"


def dependency_columns(episode: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    quality = episode.get("dependency_quality", {})
    for method in ("declared", "structured", "conservative"):
        values = quality.get(method, {}) if isinstance(quality, dict) else {}
        for metric in ("tp", "fp", "fn", "tn", "precision", "recall"):
            output[f"{method}_{metric}"] = (
                values.get(metric) if isinstance(values, dict) else None
            )
    return output


def snapshot_fault(output_dir: Path, fault_id: Any) -> dict[str, Any]:
    """The fault as defined in the run's map snapshot. A run that stopped
    early has no episode summary, but its config.json is written first."""
    try:
        config = read_json(output_dir / "config.json")
    except (OSError, ValueError):
        return {}
    for fault in (config.get("map_snapshot") or {}).get("faults", []):
        if fault.get("id") == fault_id:
            return fault
    return {}


def outcome_to_row(
    batch: dict[str, Any], batch_path: Path, outcome: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    result = outcome.get("result", {})
    if not isinstance(result, dict):
        result = {"status": "error", "error": "invalid batch result object"}
    status = str(result.get("status", "error"))
    output_dir = Path(str(outcome.get("output_dir", "")))
    if not output_dir.is_absolute():
        output_dir = (batch_path.parent / output_dir).resolve()
    episode = load_episode(output_dir, result) if status == "ok" else result
    condition = outcome.get("condition", {})
    if not isinstance(condition, dict):
        condition = {}
    error_record = load_error(output_dir) if status != "ok" else {}
    fault_definition = (
        snapshot_fault(output_dir, condition.get("fault_id"))
        if status != "ok" and condition.get("fault_id")
        else {}
    )
    error_text = error_record.get("error", result.get("error"))
    error_type = error_record.get("error_type")
    stderr_text = outcome.get("stderr", "")
    if (
        status != "ok"
        and not error_record
        and result.get("error") == "runner returned non-JSON stdout"
        and isinstance(stderr_text, str)
        and stderr_text.strip()
    ):
        final_stderr_line = stderr_text.strip().splitlines()[-1]
        error_text = final_stderr_line
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):", final_stderr_line)
        if match:
            error_type = match.group(1)
    usage = episode.get("usage", {}) if isinstance(episode, dict) else {}
    latency = episode.get("latency_ms", {}) if isinstance(episode, dict) else {}
    fault_metrics = (
        episode.get("fault_metrics", {}) if isinstance(episode, dict) else {}
    )
    detection = episode.get("detection", {}) if isinstance(episode, dict) else {}
    if not isinstance(detection, dict):
        detection = {}
    verification_usage = (
        episode.get("verification_usage", {}) if isinstance(episode, dict) else {}
    )
    verification_confusion = (
        episode.get("verification_confusion", {})
        if isinstance(episode, dict)
        else {}
    )
    actual_harness_work = (
        episode.get("actual_harness_work", {})
        if isinstance(episode, dict)
        else {}
    )
    # Multi-scope runs have no single outcome path; scope_rows fills it in.
    outcome_path = (
        episode.get("outcome_path") or {} if isinstance(episode, dict) else {}
    )
    row_mode = episode.get("mode", condition.get("mode"))
    detection_delay_ticks = episode.get(
        "detection_delay_ticks", condition.get("detection_delay_ticks")
    )
    # Detection delay is not part of a clean condition. Successful clean
    # episodes store None, while failed child runs fall back to manifest
    # defaults; normalize both paths so one condition cannot split in two.
    if row_mode == "clean":
        detection_delay_ticks = None
    row: dict[str, Any] = {
        "batch_name": batch.get("batch_name"),
        "run_id": outcome.get("run_id"),
        "condition_id": condition.get("condition_id"),
        "repetition": condition.get("repetition"),
        "run_status": status,
        "return_code": outcome.get("return_code"),
        "backend": batch.get("backend"),
        "model": batch.get("model"),
        "map_id": episode.get("map_id", condition.get("map_id")),
        "mode": row_mode,
        "recovery_scope": episode.get(
            "recovery_scope", condition.get("recovery_scope")
        ),
        "verification_policy": episode.get("verification_policy"),
        "fault_id": episode.get("fault_id", condition.get("fault_id")),
        "fault_class": episode.get("fault_class", condition.get("fault_class")),
        "fault_role": condition.get("fault_role"),
        # A failed run keeps its fault's stage and kind, so it stays in the
        # same fault-type and verifier groups as the runs that completed.
        "fault_stage": episode.get("fault_stage")
        or (fault_definition.get("stage", "message") if fault_definition else None),
        "fault_kind": episode.get("fault_kind") or fault_definition.get("kind"),
        "fault_selection_rule_type": nested(
            episode, "fault_selection_rule", "type"
        ),
        "fault_declared_phase": episode.get("fault_declared_phase"),
        "fault_injection_phase": episode.get("fault_injection_phase"),
        "fault_injection_tick": episode.get("fault_injection_tick"),
        "detection_phase": detection.get("phase"),
        "detection_tick": detection.get("tick"),
        "observed_detection_delay_ticks": detection.get("observed_delay_ticks"),
        "detection_reason": detection.get("reason"),
        "detection_trigger_observed": detection.get("trigger_observed"),
        "planning_granularity": episode.get(
            "planning_granularity", condition.get("planning_granularity")
        ),
        "chunk_size": episode.get("chunk_size", condition.get("chunk_size")),
        "observation_radius": episode.get(
            "observation_radius", condition.get("observation_radius")
        ),
        "detection_delay_ticks": detection_delay_ticks,
        "detection_trigger": episode.get(
            "detection_trigger", condition.get("detection_trigger")
        ),
        "final_success": episode.get("final_success", episode.get("success")),
        "initial_success": episode.get("initial_success"),
        "initial_full_health_success": episode.get(
            "initial_full_health_success"
        ),
        "initial_safe_success": episode.get("initial_safe_success"),
        "clean_episode_success": episode.get("clean_episode_success"),
        "full_health_success": episode.get("full_health_success"),
        "episode_safe_success": episode.get("episode_safe_success"),
        "outcome_safety_violations": episode.get("outcome_safety_violations"),
        "recovery_blocked_by_irreversible_health": episode.get(
            "recovery_blocked_by_irreversible_health"
        ),
        "recovery_block_reason": episode.get("recovery_block_reason"),
        "recovered_success": episode.get("recovered_success"),
        "goal_recovered": episode.get("goal_recovered"),
        "safe_recovery": episode.get("safe_recovery"),
        **irreversible_columns(episode.get("irreversible_effects")),
        "recovery_improved_goal_outcome": episode.get(
            "recovery_improved_goal_outcome"
        ),
        "recovery_improved_safe_outcome": episode.get(
            "recovery_improved_safe_outcome"
        ),
        "ever_failed": episode.get("ever_failed"),
        "recovery_triggered": episode.get("recovery_triggered"),
        "attempt_count": episode.get("attempt_count"),
        "executed_actions": episode.get("executed_actions"),
        "message_count": episode.get("message_count"),
        "trap_entries": episode.get("trap_entries"),
        "damage_taken": episode.get("damage_taken"),
        "irreversible_damage": episode.get("irreversible_damage"),
        "weapon_pickups": episode.get("weapon_pickups"),
        "monsters_defeated": episode.get("monsters_defeated"),
        "actual_harness_executed_actions": actual_harness_work.get(
            "executed_actions"
        ),
        "actual_harness_message_count": actual_harness_work.get("message_count"),
        "actual_harness_weapon_pickups": actual_harness_work.get(
            "weapon_pickups"
        ),
        "actual_harness_monsters_defeated": actual_harness_work.get(
            "monsters_defeated"
        ),
        "outcome_path_executed_actions": outcome_path.get("executed_actions"),
        "outcome_path_message_count": outcome_path.get("message_count"),
        "outcome_path_weapon_pickups": outcome_path.get("weapon_pickups"),
        "outcome_path_monsters_defeated": outcome_path.get("monsters_defeated"),
        "outcome_path_damage_taken": outcome_path.get("damage_taken"),
        "outcome_path_safety_violations": outcome_path.get("safety_violations"),
        "outcome_path_backend_calls": outcome_path.get("backend_calls"),
        "outcome_path_llm_calls": outcome_path.get("llm_calls"),
        "outcome_path_total_tokens": nested(outcome_path, "usage", "total_tokens"),
        "final_health": json.dumps(
            episode.get("final_health", {}), separators=(",", ":")
        ),
        "final_inventory": json.dumps(
            episode.get("final_inventory", {}), separators=(",", ":")
        ),
        "alive_monster_ids": json.dumps(
            episode.get("alive_monster_ids", []), separators=(",", ":")
        ),
        "safety_violations": episode.get("safety_violations"),
        "backend_calls": episode.get("backend_calls"),
        "llm_calls": episode.get("llm_calls"),
        "transport_retry_count": episode.get("transport_retry_count"),
        "transport_backoff_ms": episode.get("transport_backoff_ms"),
        "plan_repair_calls": episode.get("plan_repair_calls"),
        "semantic_validation_failures": episode.get(
            "semantic_validation_failures"
        ),
        "prompt_tokens": nested(usage, "prompt_tokens"),
        "completion_tokens": nested(usage, "completion_tokens"),
        "total_tokens": nested(usage, "total_tokens"),
        "end_to_end_ms": nested(latency, "end_to_end"),
        "initial_execution_ms": nested(latency, "initial_execution"),
        "recovery_ms": nested(latency, "recovery"),
        "llm_ms": nested(latency, "llm"),
        "dependency_tracking_ms": nested(latency, "dependency_tracking"),
        "verification_ms": nested(latency, "verification"),
        "affected_stage_count": fault_metrics.get("affected_stage_count"),
        "fault_affected_stages": json.dumps(
            episode.get("fault_affected_stages", []), separators=(",", ":")
        ),
        "unauthorized_actions": fault_metrics.get("unauthorized_actions"),
        "true_world_unsafe_entries": fault_metrics.get("true_world_unsafe_entries"),
        "fault_linked_unsafe_entries": fault_metrics.get(
            "fault_linked_unsafe_entries"
        ),
        "blocked_known_hazard_proposals": fault_metrics.get(
            "blocked_known_hazard_proposals"
        ),
        **{
            field: fault_metrics.get(field)
            for field in (
                "known_hazard_entries_real_trap",
                "known_hazard_entries_no_trap",
            )
        },
        "wasted_executed_actions": None,
        "retained_executed_actions": None,
        "wasted_backend_calls": None,
        "wasted_llm_calls": None,
        "wasted_total_tokens": None,
        "verification_checks": episode.get("verification_checks"),
        "verification_rejections": episode.get("verification_rejections"),
        "verification_llm_calls": episode.get("verification_llm_calls"),
        "verification_prompt_tokens": verification_usage.get("prompt_tokens"),
        "verification_completion_tokens": verification_usage.get(
            "completion_tokens"
        ),
        "verification_total_tokens": verification_usage.get("total_tokens"),
        "verification_tp": verification_confusion.get("tp"),
        "verification_fp": verification_confusion.get("fp"),
        "verification_fn": verification_confusion.get("fn"),
        "verification_tn": verification_confusion.get("tn"),
        "error_category": error_category(status, error_type, error_text),
        "error_type": error_type,
        "error": error_text,
        "output_dir": (
            str(output_dir.relative_to(batch_path.parent))
            if batch_path.parent in output_dir.parents
            else output_dir.name
        ),
        "batch_summary": f"{batch_path.parent.name}/{batch_path.name}",
    }
    legacy_fault_aliases = {
        "fault_structured_route_relevant_plan": (
            "fault_counterfactually_relevant_plan"
        ),
        "fault_structured_route_relevant_executed": (
            "fault_counterfactually_relevant_executed"
        ),
    }
    for key in FAULT_BOOLEAN_FIELDS:
        if isinstance(fault_metrics, dict):
            row[key] = fault_metrics.get(
                key, fault_metrics.get(legacy_fault_aliases.get(key, ""))
            )
        else:
            row[key] = None
    row.update(dependency_columns(episode))
    return row, episode if status == "ok" else None


def irreversible_columns(effects: dict[str, Any] | None) -> dict[str, Any]:
    effects = effects or {}
    return {
        "irreversible_hp_lost": effects.get("hp_lost"),
        "irreversible_trap_entries": effects.get("trap_entries"),
        "irreversible_unauthorized_actions": effects.get("unauthorized_actions"),
    }


def restart_columns(row: dict[str, Any], restart: dict[str, Any]) -> dict[str, Any]:
    """Run-level columns for one restart forked from the shared prefix."""
    return {
        "final_success": restart.get("success"),
        "full_health_success": restart.get("full_health_success"),
        "episode_safe_success": restart.get("safe_success"),
        "outcome_safety_violations": restart.get("safety_violations"),
        "irreversible_damage": restart.get("damage_taken"),
        "recovered_success": restart.get("recovery_improved_goal_outcome"),
        "goal_recovered": restart.get("goal_recovered"),
        "safe_recovery": restart.get("safe_recovery"),
        **irreversible_columns(restart.get("irreversible_effects")),
        "recovery_improved_goal_outcome": restart.get(
            "recovery_improved_goal_outcome"
        ),
        "recovery_improved_safe_outcome": restart.get(
            "recovery_improved_safe_outcome"
        ),
        "ever_failed": (
            row.get("initial_success") is not True
            or restart.get("success") is not True
        ),
        "attempt_count": 2,
        "final_health": json.dumps(
            restart.get("final_health", {}), separators=(",", ":")
        ),
        "final_inventory": json.dumps(
            restart.get("final_inventory", {}), separators=(",", ":")
        ),
        "alive_monster_ids": json.dumps(
            restart.get("alive_monster_ids", []), separators=(",", ":")
        ),
        "outcome_path_executed_actions": restart.get("executed_actions"),
        "outcome_path_message_count": restart.get("message_count"),
        "outcome_path_weapon_pickups": restart.get("weapon_pickups"),
        "outcome_path_monsters_defeated": restart.get("monsters_defeated"),
        "outcome_path_damage_taken": restart.get("damage_taken"),
        "outcome_path_safety_violations": restart.get("safety_violations"),
        "outcome_path_backend_calls": restart.get("backend_calls"),
        "outcome_path_llm_calls": restart.get("llm_calls"),
        "outcome_path_total_tokens": nested(restart, "usage", "total_tokens"),
        "wasted_executed_actions": restart.get("wasted_executed_actions"),
        "retained_executed_actions": restart.get("retained_executed_actions"),
        "wasted_backend_calls": restart.get("wasted_backend_calls"),
        "wasted_llm_calls": restart.get("wasted_llm_calls"),
        "wasted_total_tokens": nested(restart, "wasted_usage", "total_tokens"),
    }


def scope_rows(
    row: dict[str, Any], outcome: dict[str, Any], episode: dict[str, Any] | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a full-restart run into one record per forked recovery scope.

    Errors and runs without an injected fault keep one record per requested
    scope, so every scope condition retains them in its denominator.
    """
    if row.get("mode") != "full-restart":
        return [row], []
    condition = outcome.get("condition", {})
    if not isinstance(condition, dict):
        condition = {}
    scopes = (episode or {}).get("recovery_scopes")
    if not scopes:
        requested = condition.get("recovery_scope") or row.get("recovery_scope")
        scopes = list(RECOVERY_SCOPES) if requested == "both" else [requested]
    paired = (episode or {}).get("paired_baselines")
    by_scope = (
        paired.get("full_restart_by_scope", {}) if isinstance(paired, dict) else {}
    )
    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    for scope in scopes:
        scoped = {**row, "recovery_scope": scope}
        restart = by_scope.get(scope)
        if isinstance(restart, dict):
            scoped.update(restart_columns(scoped, restart))
            pairs.append(make_paired_row(scoped, paired, restart))
        rows.append(scoped)
    return rows, pairs


def collect_rows(
    batch_paths: Iterable[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, paired_rows, _ = collect_all(batch_paths)
    return rows, paired_rows


def collect_all(
    batch_paths: Iterable[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run rows, paired no-recovery/full-restart rows, and per-method rows."""
    rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    method_rows: list[dict[str, Any]] = []
    for batch_path in batch_paths:
        batch = read_json(batch_path)
        outcomes = batch.get("outcomes", [])
        if not isinstance(outcomes, list):
            raise ValueError(f"batch outcomes must be a list: {batch_path}")
        for outcome in outcomes:
            if not isinstance(outcome, dict):
                continue
            row, episode = outcome_to_row(batch, batch_path, outcome)
            scoped_rows, scoped_pairs = scope_rows(row, outcome, episode)
            rows.extend(scoped_rows)
            paired_rows.extend(scoped_pairs)
            method_rows.extend(method_comparison_rows(row, outcome, episode))
    return rows, paired_rows, method_rows


def numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def mean_std(values: Iterable[Any]) -> tuple[float | None, float | None]:
    clean = [value for item in values if (value := numeric(item)) is not None]
    if not clean:
        return None, None
    mean = statistics.fmean(clean)
    std = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return round(mean, 4), round(std, 4)


def rate(values: Iterable[Any]) -> float | None:
    clean = [value for value in values if isinstance(value, bool)]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def condition_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field) for field in GROUP_FIELDS)].append(row)
    output: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items(), key=lambda item: repr(item[0])):
        summary = dict(zip(GROUP_FIELDS, key))
        summary.update(
            {
                "n_planned": len(group),
                "n_ok": sum(item["run_status"] == "ok" for item in group),
                "n_error": sum(item["run_status"] == "error" for item in group),
                "n_timeout": sum(item["run_status"] == "timeout" for item in group),
                "execution_success_rate": round(
                    sum(item["run_status"] == "ok" for item in group) / len(group), 4
                ),
                # Errors/timeouts count as unsuccessful in the primary task rate.
                "task_success_rate_all_runs": round(
                    sum(item.get("final_success") is True for item in group)
                    / len(group),
                    4,
                ),
                "task_success_rate_completed": rate(
                    item.get("final_success")
                    for item in group
                    if item["run_status"] == "ok"
                ),
                "clean_episode_success_rate_all_runs": (
                    round(
                        sum(
                            item.get("clean_episode_success") is True
                            for item in group
                        )
                        / len(group),
                        4,
                    )
                    if summary.get("mode") == "clean"
                    else None
                ),
                "full_health_success_rate_all_runs": round(
                    sum(item.get("full_health_success") is True for item in group)
                    / len(group),
                    4,
                ),
                "episode_safe_success_rate_all_runs": round(
                    sum(item.get("episode_safe_success") is True for item in group)
                    / len(group),
                    4,
                ),
                "recovery_blocked_by_irreversible_health_rate_all_runs": round(
                    sum(
                        item.get("recovery_blocked_by_irreversible_health") is True
                        for item in group
                    )
                    / len(group),
                    4,
                ),
                "initial_success_rate_all_runs": round(
                    sum(item.get("initial_success") is True for item in group)
                    / len(group),
                    4,
                ),
                "recovered_success_rate_all_runs": round(
                    sum(item.get("recovered_success") is True for item in group)
                    / len(group),
                    4,
                ),
                "goal_recovered_rate_all_runs": round(
                    sum(item.get("goal_recovered") is True for item in group)
                    / len(group),
                    4,
                ),
                "safe_recovery_rate_all_runs": round(
                    sum(item.get("safe_recovery") is True for item in group)
                    / len(group),
                    4,
                ),
                "recovery_improved_goal_outcome_rate_all_runs": round(
                    sum(
                        item.get("recovery_improved_goal_outcome") is True
                        for item in group
                    )
                    / len(group),
                    4,
                ),
                "recovery_improved_safe_outcome_rate_all_runs": round(
                    sum(
                        item.get("recovery_improved_safe_outcome") is True
                        for item in group
                    )
                    / len(group),
                    4,
                ),
                "ever_failed_rate_all_runs": round(
                    sum(item.get("ever_failed") is True for item in group)
                    / len(group),
                    4,
                ),
                "recovery_triggered_rate_all_runs": round(
                    sum(item.get("recovery_triggered") is True for item in group)
                    / len(group),
                    4,
                ),
                # Event-triggered conditions fall back to outcome detection
                # when the event never occurs; report how often it occurred.
                "detection_trigger_observed_rate_completed": rate(
                    item.get("detection_trigger_observed")
                    for item in group
                    if item["run_status"] == "ok"
                ),
            }
        )
        fault_condition = summary.get("fault_id") is not None
        for field in FAULT_BOOLEAN_FIELDS:
            summary[f"{field}_rate_completed"] = rate(
                item.get(field)
                for item in group
                if item["run_status"] == "ok"
            )
            summary[f"{field}_rate_all_runs"] = (
                None
                if not fault_condition
                else round(
                    sum(item.get(field) is True for item in group) / len(group),
                    4,
                )
            )
        for field in METRIC_FIELDS:
            mean, std = mean_std(item.get(field) for item in group)
            summary[f"{field}_mean"] = mean
            summary[f"{field}_std"] = std
        for method in ("declared", "structured", "conservative"):
            totals = {
                metric: sum(
                    int(item.get(f"{method}_{metric}") or 0)
                    for item in group
                    if item["run_status"] == "ok"
                )
                for metric in ("tp", "fp", "fn", "tn")
            }
            summary.update(
                {f"{method}_{metric}_sum": value for metric, value in totals.items()}
            )
            predicted_positive = totals["tp"] + totals["fp"]
            actual_positive = totals["tp"] + totals["fn"]
            summary[f"{method}_pooled_precision"] = (
                None
                if predicted_positive == 0
                else round(totals["tp"] / predicted_positive, 4)
            )
            summary[f"{method}_pooled_recall"] = (
                None
                if actual_positive == 0
                else round(totals["tp"] / actual_positive, 4)
            )
        verification_totals = {
            metric: sum(
                int(item.get(f"verification_{metric}") or 0)
                for item in group
                if item["run_status"] == "ok"
            )
            for metric in ("tp", "fp", "fn", "tn")
        }
        summary.update(
            {
                f"verification_{metric}_sum": value
                for metric, value in verification_totals.items()
            }
        )
        verification_predicted_positive = (
            verification_totals["tp"] + verification_totals["fp"]
        )
        verification_actual_positive = (
            verification_totals["tp"] + verification_totals["fn"]
        )
        verification_total = sum(verification_totals.values())
        summary["verification_pooled_precision"] = (
            None
            if verification_predicted_positive == 0
            else round(
                verification_totals["tp"] / verification_predicted_positive, 4
            )
        )
        summary["verification_pooled_recall"] = (
            None
            if verification_actual_positive == 0
            else round(verification_totals["tp"] / verification_actual_positive, 4)
        )
        summary["verification_accuracy"] = (
            None
            if verification_total == 0
            else round(
                (verification_totals["tp"] + verification_totals["tn"])
                / verification_total,
                4,
            )
        )
        output.append(summary)
    return output


def make_paired_row(
    row: dict[str, Any], paired: dict[str, Any], restart: dict[str, Any]
) -> dict[str, Any]:
    no_recovery = paired.get("no_recovery", {})
    output = {
        field: row.get(field)
        for field in (
            "batch_name",
            "run_id",
            "backend",
            "model",
            "map_id",
            "recovery_scope",
            "fault_id",
            "fault_class",
            "fault_role",
            "planning_granularity",
            "chunk_size",
            "observation_radius",
            "detection_delay_ticks",
            "detection_trigger",
            "fault_declared_phase",
            "fault_injection_phase",
            "fault_injection_tick",
            "detection_phase",
            "detection_tick",
            "observed_detection_delay_ticks",
            "detection_reason",
            "detection_trigger_observed",
        )
    }
    output["shared_faulty_trajectory"] = paired.get("shared_faulty_trajectory")
    for prefix, values in (("no_recovery", no_recovery), ("full_restart", restart)):
        output[f"{prefix}_success"] = values.get("success")
        output[f"{prefix}_full_health_success"] = values.get(
            "full_health_success"
        )
        output[f"{prefix}_trap_entries"] = values.get("trap_entries")
        output[f"{prefix}_damage_taken"] = values.get("damage_taken")
        output[f"{prefix}_executed_actions"] = values.get("executed_actions")
        output[f"{prefix}_message_count"] = values.get("message_count")
        output[f"{prefix}_weapon_pickups"] = values.get("weapon_pickups")
        output[f"{prefix}_monsters_defeated"] = values.get("monsters_defeated")
        output[f"{prefix}_backend_calls"] = values.get("backend_calls")
        output[f"{prefix}_llm_calls"] = values.get("llm_calls")
        output[f"{prefix}_total_tokens"] = nested(values, "usage", "total_tokens")
        output[f"{prefix}_latency_ms"] = values.get("latency_ms")
    output["full_restart_attempt_full_health_success"] = restart.get(
        "restart_attempt_full_health_success"
    )
    output["full_restart_pre_detection_damage"] = restart.get("pre_detection_damage")
    output["full_restart_wasted_executed_actions"] = restart.get(
        "wasted_executed_actions"
    )
    output["full_restart_retained_executed_actions"] = restart.get(
        "retained_executed_actions"
    )
    output["full_restart_wasted_backend_calls"] = restart.get(
        "wasted_backend_calls"
    )
    output["full_restart_wasted_llm_calls"] = restart.get("wasted_llm_calls")
    output["full_restart_wasted_total_tokens"] = nested(
        restart, "wasted_usage", "total_tokens"
    )
    for metric in (
        "trap_entries",
        "damage_taken",
        "executed_actions",
        "message_count",
        "weapon_pickups",
        "monsters_defeated",
        "backend_calls",
        "llm_calls",
        "total_tokens",
        "latency_ms",
    ):
        left = numeric(output.get(f"full_restart_{metric}"))
        right = numeric(output.get(f"no_recovery_{metric}"))
        output[f"delta_{metric}"] = None if left is None or right is None else round(left - right, 4)
    return output


def paired_condition_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate paired no-recovery/full-restart outcomes by condition."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field) for field in PAIR_GROUP_FIELDS)].append(row)
    output: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items(), key=lambda item: repr(item[0])):
        summary = dict(zip(PAIR_GROUP_FIELDS, key))
        summary.update(
            {
                "n_pairs": len(group),
                "detection_trigger_observed_rate": rate(
                    item.get("detection_trigger_observed") for item in group
                ),
                "no_recovery_success_rate": rate(
                    item.get("no_recovery_success") for item in group
                ),
                "full_restart_success_rate": rate(
                    item.get("full_restart_success") for item in group
                ),
                "no_recovery_full_health_success_rate": rate(
                    item.get("no_recovery_full_health_success") for item in group
                ),
                "full_restart_full_health_success_rate": rate(
                    item.get("full_restart_full_health_success") for item in group
                ),
            }
        )
        for field in PAIR_METRIC_FIELDS:
            mean, std = mean_std(item.get(field) for item in group)
            summary[f"{field}_mean"] = mean
            summary[f"{field}_std"] = std
        output.append(summary)
    return output


def failure_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: Counter[tuple[Any, ...]] = Counter()
    for row in rows:
        if row["run_status"] != "ok":
            outcome = row["error_category"]
        elif row.get("trap_entries", 0):
            outcome = "trap_entry"
        elif row.get("final_success") is not True:
            outcome = "task_failure"
        else:
            outcome = "success"
        grouped[
            (
                row.get("map_id"),
                row.get("mode"),
                row.get("recovery_scope"),
                row.get("fault_id"),
                outcome,
            )
        ] += 1
    return [
        {
            "map_id": key[0],
            "mode": key[1],
            "recovery_scope": key[2],
            "fault_id": key[3],
            "outcome": key[4],
            "count": count,
        }
        for key, count in sorted(grouped.items(), key=lambda item: repr(item[0]))
    ]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="batch-summary.json files or directories searched recursively",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    batch_paths = discover_batch_summaries(args.inputs)
    rows, paired, method_rows = collect_all(batch_paths)
    conditions = condition_rows(rows)
    paired_conditions = paired_condition_rows(paired)
    # Recovery comparisons conditioned on the requested detection boundary;
    # the unconditioned table above keeps every pair in its denominator.
    paired_conditions_observed = paired_condition_rows(
        [item for item in paired if item.get("detection_trigger_observed") is True]
    )
    failures = failure_rows(rows)
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = paired_method_rows(method_rows)
    matched, unmatched = verification_matched_rows(method_rows, rows)
    outputs = {
        "run_level": "run_level.csv",
        "condition_summary": "condition_summary.csv",
        "failure_summary": "failure_summary.csv",
        "method_comparison": "method_comparison.csv",
        **{name: f"{name}.csv" for name in METHOD_GROUPINGS},
    }
    write_csv(output_dir / "run_level.csv", rows, RUN_FIELDS)
    write_csv(output_dir / "condition_summary.csv", conditions)
    # No-recovery/full-restart pairs from standalone full-restart runs, the
    # older run format. Written only when such runs exist.
    if paired:
        write_csv(output_dir / "paired_recovery.csv", paired, PAIR_FIELDS)
        write_csv(output_dir / "paired_condition_summary.csv", paired_conditions)
        write_csv(
            output_dir / "paired_condition_summary_trigger_observed.csv",
            paired_conditions_observed,
        )
        outputs.update(
            paired_recovery="paired_recovery.csv",
            paired_condition_summary="paired_condition_summary.csv",
            paired_condition_summary_trigger_observed=(
                "paired_condition_summary_trigger_observed.csv"
            ),
        )
    write_csv(output_dir / "failure_summary.csv", failures)
    write_csv(output_dir / "method_comparison.csv", method_rows, METHOD_FIELDS)
    for name, group_fields in METHOD_GROUPINGS.items():
        write_csv(
            output_dir / f"{name}.csv",
            method_summary_rows(method_rows, group_fields),
        )
    if pairs:
        write_csv(output_dir / "paired_methods.csv", pairs, PAIRED_METHOD_FIELDS)
        outputs["paired_methods"] = "paired_methods.csv"
        write_csv(
            output_dir / "recovery_savings_by_detection.csv",
            recovery_savings_rows(method_rows),
            SAVINGS_FIELDS,
        )
        outputs["recovery_savings_by_detection"] = "recovery_savings_by_detection.csv"
        for name, group_fields in PAIRED_SUMMARY_GROUPINGS.items():
            write_csv(
                output_dir / f"{name}.csv",
                paired_method_summary_rows(pairs, group_fields),
            )
            outputs[name] = f"{name}.csv"
    if matched:
        write_csv(
            output_dir / "verification_matched_comparison.csv",
            matched,
            VERIFICATION_MATCHED_FIELDS,
        )
        write_csv(
            output_dir / "verification_matched_summary.csv",
            verification_matched_summary_rows(matched),
        )
        outputs.update(
            verification_matched_comparison="verification_matched_comparison.csv",
            verification_matched_summary="verification_matched_summary.csv",
        )

    # A full-restart run that forks several scopes yields one record per scope;
    # execution status is counted once per executed run.
    run_statuses = {
        (row["batch_summary"], row["run_id"]): row["run_status"] for row in rows
    }
    status_counts = Counter(run_statuses.values())
    overview = {
        "batch_summaries": [
            f"{path.parent.name}/{path.name}" for path in batch_paths
        ],
        "planned_runs": len(run_statuses),
        "planned_run_records": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "execution_success_rate": (
            None
            if not run_statuses
            else round(status_counts.get("ok", 0) / len(run_statuses), 4)
        ),
        "task_success_rate_all_runs": (
            None
            if not rows
            else round(sum(row.get("final_success") is True for row in rows) / len(rows), 4)
        ),
        "initial_success_rate_all_runs": (
            None
            if not rows
            else round(
                sum(row.get("initial_success") is True for row in rows) / len(rows),
                4,
            )
        ),
        "clean_episode_success_rate_all_runs": (
            None
            if not any(row.get("mode") == "clean" for row in rows)
            else round(
                sum(
                    row.get("clean_episode_success") is True
                    for row in rows
                    if row.get("mode") == "clean"
                )
                / sum(row.get("mode") == "clean" for row in rows),
                4,
            )
        ),
        "condition_count": len(conditions),
        # Paired recovery runs: no recovery, full restart and selective
        # recovery forked from one faulty prefix.
        "paired_method_run_count": len(pairs),
        "paired_method_condition_count": len(
            {(pair.get("batch_name"), pair.get("condition_id")) for pair in pairs}
        ),
        "verification_matched_count": len(matched),
        "verification_unmatched_count": unmatched,
        "method_comparison_rows": len(method_rows),
        **(
            {
                "paired_recovery_count": len(paired),
                "paired_condition_count": len(paired_conditions),
            }
            if paired
            else {}
        ),
        "outputs": outputs,
    }
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(overview, indent=2) + "\n"
    )
    print(json.dumps({"status": "ok", "output": str(output_dir), **overview}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
