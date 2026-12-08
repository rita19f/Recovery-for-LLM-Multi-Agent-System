"""Scripted tests for the selective-recovery reuse rule and its metrics.

m4 separates conservative from structured dependencies: P1's early plans do
not touch the reported trap, so only structured dependencies keep them. m5
shows unsafe reuse: with a lossy self-report (route-hazards), declared
dependencies miss the overdue weapon report and reuse a plan that walks into
the monster unarmed.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from recovery_harness import (  # noqa: E402
    ScriptedBackend,
    artifact_dependency_ids,
    run_experiment,
    structured_dependency_ids,
    validate_map,
)


MECHANICS_DIR = PROJECT_ROOT / "maps" / "cand" / "mechanics"


def load(name: str) -> dict:
    return json.loads((MECHANICS_DIR / f"{name}.json").read_text())


def recover(
    data: dict,
    fault_id: str,
    mode: str = "selective-recovery",
    method: str = "conservative",
    declarations: str = "all",
) -> dict:
    return run_experiment(
        data,
        ScriptedBackend(declaration_policy=declarations),
        mode=mode,
        fault_id=fault_id,
        planning_granularity="chunk",
        chunk_size=3,
        dependency_method=method,
        detection_trigger="after-fault-linked-harm",
    )


def outcome(result: dict) -> dict:
    return result["paired_baselines"]["recovery_outcome"]


class StructuredDependencyTest(unittest.TestCase):
    def test_structured_set_keeps_route_region_weapons_and_requests(self) -> None:
        facts = [
            {"fact_type": "hazard", "cell": [3, 1], "dependency_id": "near"},
            {"fact_type": "hazard", "cell": [9, 9], "dependency_id": "far"},
            {"fact_type": "monster", "cell": [2, 0], "dependency_id": "monster"},
            {
                "fact_type": "weapon",
                "cell": [9, 0],
                "usable_by_you": True,
                "dependency_id": "sword",
            },
            {
                "fact_type": "weapon",
                "cell": [0, 9],
                "usable_by_you": False,
                "dependency_id": "other-sword",
            },
            {"fact_type": "request", "cell": [5, 5], "dependency_id": "request"},
        ]
        self.assertEqual(
            structured_dependency_ids(
                facts, current_cell=[0, 0], path_cells=[[1, 0], [2, 0], [3, 0]]
            ),
            ["monster", "near", "request", "sword"],
        )

    def test_empty_structured_set_does_not_fall_back_to_prompt_inputs(self) -> None:
        plan = {
            "artifact_type": "plan",
            "input_artifact_ids": ["fault"],
            "declared_dependency_ids": ["fault"],
            "compiler_dependency_ids": [],
        }
        self.assertEqual(artifact_dependency_ids(plan, "structured"), [])
        self.assertEqual(artifact_dependency_ids(plan, "conservative"), ["fault"])


class ReusePrecisionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load("m4_far_report")
        validate_map(self.data)

    def test_structured_reuses_unaffected_plans_that_conservative_discards(self) -> None:
        checkpoint = outcome(
            recover(self.data, "f-far-trap-shift", mode="checkpoint-restart")
        )
        conservative = outcome(recover(self.data, "f-far-trap-shift"))
        structured = outcome(
            recover(self.data, "f-far-trap-shift", method="structured")
        )
        for item in (checkpoint, conservative, structured):
            self.assertTrue(item["goal_recovered"])
            self.assertTrue(item["safe_recovery"])
        self.assertLess(
            structured["invalidated_artifact_count"],
            conservative["invalidated_artifact_count"],
        )
        self.assertGreater(
            structured["reused_artifact_count"],
            conservative["reused_artifact_count"],
        )
        self.assertLess(structured["backend_calls"], conservative["backend_calls"])
        self.assertLessEqual(conservative["backend_calls"], checkpoint["backend_calls"])
        self.assertEqual(structured["reused_plan_safety_violations"], 0)

    def test_reuse_candidates_exist_before_detection(self) -> None:
        result = recover(self.data, "f-far-trap-shift", method="structured")
        first = result["attempts"][0]
        detected = {
            artifact["artifact_id"]
            for artifact in first["artifacts"][: first["detection"]["artifact_count"]]
        }
        reused = [
            decision["source_artifact_id"]
            for decision in outcome(result)["reuse_decisions"]
            if decision["decision"] == "reused"
        ]
        self.assertTrue(reused)
        self.assertTrue(set(reused) <= detected)
        invalidated = set(outcome(result)["invalidated_artifact_ids"])
        self.assertTrue(invalidated <= detected)

    def test_scripted_conservative_branch_matches_checkpoint_outcome(self) -> None:
        # Deterministic regression only: a reused scripted plan is the plan the
        # planner would regenerate. LLM branches may legitimately differ.
        checkpoint = outcome(
            recover(self.data, "f-far-trap-shift", mode="checkpoint-restart")
        )
        for method in ("conservative", "structured"):
            selective = outcome(recover(self.data, "f-far-trap-shift", method=method))
            for key in ("success", "final_health", "final_inventory", "damage_taken"):
                self.assertEqual(selective[key], checkpoint[key], (method, key))


class UnsafeReuseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load("m5_unreported_sword")
        validate_map(self.data)

    def test_lossy_declarations_reuse_a_plan_into_the_monster(self) -> None:
        declared = outcome(
            recover(
                self.data,
                "f-sword-report-timeout",
                method="declared",
                declarations="route-hazards",
            )
        )
        self.assertTrue(declared["goal_recovered"])
        self.assertFalse(declared["safe_recovery"])
        self.assertGreater(declared["reused_plan_safety_violations"], 0)
        self.assertTrue(declared["unsafe_reused_artifact_ids"])

    def test_structured_and_full_declarations_stay_safe(self) -> None:
        for method, declarations in (
            ("structured", "route-hazards"),
            ("declared", "all"),
            ("conservative", "all"),
        ):
            item = outcome(
                recover(
                    self.data,
                    "f-sword-report-timeout",
                    method=method,
                    declarations=declarations,
                )
            )
            self.assertTrue(item["safe_recovery"], (method, declarations))
            self.assertEqual(item["reused_plan_safety_violations"], 0)


class RecoveryMetricsTest(unittest.TestCase):
    def test_irreversible_effects_and_fault_identity_are_reported(self) -> None:
        result = recover(load("m5_unreported_sword"), "f-sword-report-timeout")
        method = outcome(result)
        self.assertTrue(method["goal_recovered"])
        self.assertTrue(method["safe_recovery"])
        # HP lost before detection stays lost; the recovery itself adds none.
        self.assertEqual(method["pre_detection_irreversible_effects"]["hp_lost"], 1)
        self.assertEqual(method["irreversible_effects"]["hp_lost"], 1)
        self.assertTrue(method["irreversible_effects_preserved"])
        self.assertFalse(method["safe_success"])
        self.assertEqual(result["irreversible_effects"], method["irreversible_effects"])
        identity = result["fault_identity"]
        self.assertEqual(identity["fault_identity_source"], "supplied_oracle")
        self.assertFalse(identity["automated_detection"])
        self.assertEqual(
            identity["recovery_root_artifact_id"],
            result["attempts"][0]["fault_artifact_id"],
        )

    def test_unarmed_monster_encounter_links_later_observers(self) -> None:
        result = run_experiment(
            load("m1_shared_corridor"),
            ScriptedBackend(),
            mode="no-recovery",
            fault_id="f-sword-offset",
            planning_granularity="chunk",
            chunk_size=3,
        )
        artifacts = result["attempts"][0]["artifacts"]
        writes = {
            artifact["artifact_id"]
            for artifact in artifacts
            if artifact["artifact_type"] == "object_state"
        }
        self.assertTrue(writes)
        readers = [
            artifact
            for artifact in artifacts
            if artifact.get("fact_type") == "monster"
            and set(artifact.get("source_ids", [])) & writes
        ]
        self.assertTrue(readers)


if __name__ == "__main__":
    unittest.main()
