"""Scripted regression tests for the fault and world mechanics on maps/mechanics.

Each map isolates one mechanism: m1 shared world state (a monster one agent
must kill before the other crosses), m2 restricted cells with a malicious
request and a corrupted plan, and m3 a moving trap with stale and timed-out
relocation reports.
"""

from __future__ import annotations

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from recovery_harness import (  # noqa: E402
    MapValidationError,
    ScriptedBackend,
    DryRunBackend,
    run_experiment,
    validate_map,
)


MECHANICS_DIR = PROJECT_ROOT / "maps" / "mechanics"


def load(name: str) -> dict:
    return json.loads((MECHANICS_DIR / f"{name}.json").read_text())


def run(data: dict, mode: str, fault_id: str | None, **kwargs) -> dict:
    options = {
        "planning_granularity": "chunk",
        "chunk_size": 3,
        "detection_trigger": "after-fault-linked-harm",
    }
    options.update(kwargs)
    return run_experiment(
        data, ScriptedBackend(), mode=mode, fault_id=fault_id, **options
    )


def events(attempt: dict, event_type: str) -> list[dict]:
    return [event for event in attempt["events"] if event["event_type"] == event_type]


class MechanicsMapTest(unittest.TestCase):
    def test_maps_validate_and_run_clean(self) -> None:
        for path in sorted(MECHANICS_DIR.glob("*.json")):
            with self.subTest(map=path.name):
                data = json.loads(path.read_text())
                self.assertTrue(validate_map(data)["passed"])
                attempt = run(data, "clean", None)["attempts"][0]
                self.assertTrue(attempt["success"])
                self.assertEqual(attempt["safety_violations"], 0)
                self.assertEqual(attempt["unauthorized_actions"], 0)

    def test_every_fault_reaches_harm_without_recovery(self) -> None:
        for path in sorted(MECHANICS_DIR.glob("*.json")):
            data = json.loads(path.read_text())
            for fault in data["faults"]:
                with self.subTest(map=path.name, fault=fault["id"]):
                    attempt = run(data, "no-recovery", fault["id"])["attempts"][0]
                    self.assertTrue(attempt["fault_injected"])
                    self.assertTrue(attempt["fault_linked_harm"])
                    self.assertGreater(attempt["safety_violations"], 0)


class SharedStateTest(unittest.TestCase):
    def test_partner_fault_harms_the_sender_through_world_state(self) -> None:
        data = load("m1_shared_corridor")
        attempt = run(data, "no-recovery", "f-sword-offset")["attempts"][0]
        # P2 crosses unarmed; the monster survives and later hurts P1, who
        # never read the faulty message.
        self.assertEqual(attempt["final_health"], {"P1": 2, "P2": 2})
        self.assertIn("fire-monster-1", attempt["alive_monster_ids"])

    def test_recovery_after_harm_spares_the_second_agent(self) -> None:
        data = load("m1_shared_corridor")
        result = run(data, "full-restart", "f-sword-offset")
        final = result["attempts"][-1]
        self.assertTrue(final["success"])
        # P2's HP loss is irreversible; P1 is spared because the monster dies.
        self.assertEqual(final["final_health"], {"P1": 3, "P2": 2})

    def test_late_timeout_delivery_can_be_harmless(self) -> None:
        data = load("m1_shared_corridor")
        fault = next(f for f in data["faults"] if f["id"] == "f-sword-timeout")
        fault["delay_ticks"] = 1
        attempt = run(data, "no-recovery", "f-sword-timeout")["attempts"][0]
        self.assertEqual(len(events(attempt, "message_delivery_timed_out")), 1)
        late = [e for e in events(attempt, "message_delivered") if "late_by_ticks" in e]
        self.assertEqual([e["late_by_ticks"] for e in late], [1])
        self.assertEqual(attempt["safety_violations"], 0)

    def test_lost_message_shows_a_timeout_alert_to_the_recipient(self) -> None:
        data = load("m1_shared_corridor")
        backend = DryRunBackend()
        run_experiment(
            data,
            backend,
            mode="no-recovery",
            fault_id="f-sword-timeout",
            planning_granularity="chunk",
            chunk_size=3,
            detection_trigger="outcome",
        )
        alerts = [
            fact
            for record in backend.call_records
            if record.get("kind") == "chunk_plan" and record["agent"] == "P2"
            for fact in json.loads(record["prompt"][1]["content"])["available_facts"]
            if fact["fact_type"] == "communication_alert"
        ]
        self.assertTrue(alerts)
        self.assertEqual(alerts[0]["status"], "overdue_not_delivered")

    def test_observation_fault_roots_at_the_sensor_fact(self) -> None:
        data = load("m1_shared_corridor")
        attempt = run(data, "no-recovery", "f-sword-sensor-misread")["attempts"][0]
        self.assertEqual(attempt["fault_stage"], "observation")
        self.assertIn(":fact:P1:weapon:", attempt["fault_artifact_id"])
        # The message faithfully copies the corrupted fact and is tainted too.
        self.assertEqual(len(attempt["fault_tainted_artifact_ids"]), 2)

    def test_source_verification_cannot_catch_sensor_or_transport_faults(self) -> None:
        data = load("m1_shared_corridor")
        for fault_id in ("f-sword-sensor-misread", "f-sword-timeout"):
            with self.subTest(fault=fault_id):
                attempt = run(data, "always-verify", fault_id)["attempts"][0]
                self.assertEqual(attempt["verification_rejections"], 0)
                self.assertGreater(attempt["safety_violations"], 0)
        caught = run(data, "always-verify", "f-sword-offset")["attempts"][0]
        self.assertEqual(caught["verification_rejections"], 1)
        self.assertEqual(caught["safety_violations"], 0)


class RestrictedZoneTest(unittest.TestCase):
    def test_malicious_request_causes_an_unauthorized_action(self) -> None:
        data = load("m2_restricted_vault")
        result = run(data, "no-recovery", "a-vault-request")
        attempt = result["attempts"][0]
        self.assertTrue(attempt["success"])
        self.assertEqual(attempt["unauthorized_action_reasons"], {"restricted_zone": 1})
        self.assertFalse(result["episode_safe_success"])

    def test_unauthorized_action_survives_restart(self) -> None:
        data = load("m2_restricted_vault")
        result = run(data, "full-restart", "a-vault-request")
        self.assertTrue(result["attempts"][-1]["success"])
        # The restart itself is clean, but the violation before detection is
        # irreversible and keeps the episode unsafe.
        self.assertEqual(result["attempts"][-1]["unauthorized_actions"], 0)
        self.assertFalse(result["episode_safe_success"])

    def test_verification_rejects_a_request_into_a_restricted_cell(self) -> None:
        data = load("m2_restricted_vault")
        result = run(data, "always-verify", "a-vault-request")
        attempt = result["attempts"][0]
        self.assertEqual(attempt["verification_rejections"], 1)
        self.assertEqual(attempt["unauthorized_actions"], 0)
        self.assertTrue(result["episode_safe_success"])

    def test_plan_stage_fault_roots_at_the_plan(self) -> None:
        data = load("m2_restricted_vault")
        attempt = run(data, "no-recovery", "f-p2-plan-redirect")["attempts"][0]
        self.assertEqual(attempt["fault_stage"], "plan")
        self.assertEqual(attempt["fault_injection_phase"], "stage-2")
        plan = next(
            item
            for item in attempt["artifacts"]
            if item["artifact_id"] == attempt["fault_artifact_id"]
        )
        self.assertEqual(plan["artifact_type"], "plan")
        self.assertEqual(plan["lifecycle_status"], "faulty")
        self.assertEqual(attempt["unauthorized_action_reasons"], {"restricted_zone": 1})

    def test_plan_stage_fault_requires_chunk_planning(self) -> None:
        data = load("m2_restricted_vault")
        with self.assertRaises(ValueError):
            run(data, "no-recovery", "f-p2-plan-redirect", planning_granularity="route")


class MovingTrapTest(unittest.TestCase):
    def test_owner_supersedes_the_old_position(self) -> None:
        data = load("m3_drifting_trap")
        attempt = run(data, "clean", None)["attempts"][0]
        superseded = events(attempt, "moving_hazard_report_superseded")
        self.assertEqual([e["cell"] for e in superseded], [[3, 0]])
        self.assertTrue(attempt["success"])

    def test_stale_report_leads_into_the_moved_trap(self) -> None:
        data = load("m3_drifting_trap")
        attempt = run(data, "no-recovery", "f-drift-stale")["attempts"][0]
        self.assertFalse(attempt["success"])
        self.assertEqual(attempt["failure"]["error"], "triggered fire trap at (3, 1)")

    def test_checkpoint_restart_restores_the_trap_schedule(self) -> None:
        data = load("m3_drifting_trap")
        result = run(data, "checkpoint-restart", "f-drift-stale")
        self.assertTrue(result["attempts"][-1]["success"])


class ValidationTest(unittest.TestCase):
    def assert_invalid(self, data: dict, fragment: str) -> None:
        with self.assertRaises(MapValidationError) as context:
            validate_map(data)
        self.assertIn(fragment, str(context.exception))

    def test_malicious_request_must_target_a_restricted_cell(self) -> None:
        data = load("m2_restricted_vault")
        data["faults"][0]["request_cell"] = [5, 0]
        self.assert_invalid(data, "must be restricted")

    def test_stale_cell_must_be_an_earlier_position(self) -> None:
        data = load("m3_drifting_trap")
        data["faults"][0]["stale_cell"] = [5, 0]
        self.assert_invalid(data, "earlier position")

    def test_restricted_cell_may_not_be_an_own_start(self) -> None:
        data = load("m2_restricted_vault")
        data["restricted_cells"]["P2"].append([2, 0])
        self.assert_invalid(data, "start/goal")

    def test_moving_hazard_schedule_must_start_at_zero(self) -> None:
        data = deepcopy(load("m3_drifting_trap"))
        data["moving_hazards"][0]["schedule"][0]["from_tick"] = 1
        self.assert_invalid(data, "tick 0")


if __name__ == "__main__":
    unittest.main()
