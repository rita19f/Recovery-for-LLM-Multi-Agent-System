"""Checks for the map suite, its batch manifest and per-method aggregation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from aggregate_results import (  # noqa: E402
    METHOD_GROUPINGS,
    PAIRED_METHODS,
    collect_all,
    method_summary_rows,
    outcome_to_row,
    paired_method_rows,
    paired_method_summary_rows,
    recovery_savings_rows,
    verification_matched_rows,
)
from build_suite_batch import VERIFY_FAULTS, VERIFY_MODES, build_manifest  # noqa: E402
from check_suite import check_map, suite_maps  # noqa: E402


MANIFEST = PROJECT_ROOT / "configs" / "suite_batch.json"
RUN_BATCH = PROJECT_ROOT / "scripts" / "run_batch.py"


def load_suite() -> dict[str, list[dict]]:
    tiers: dict[str, list[dict]] = {"easy": [], "medium": [], "hard": []}
    for path in suite_maps():
        tiers[path.parent.name].append(json.loads(path.read_text()))
    return tiers


class SuiteCompositionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tiers = load_suite()
        self.faults = [
            fault for maps in self.tiers.values() for data in maps for fault in data["faults"]
        ]

    def test_tier_sizes_and_secondary_faults(self) -> None:
        self.assertEqual({tier: len(maps) for tier, maps in self.tiers.items()},
                         {"easy": 15, "medium": 9, "hard": 6})
        for tier, maps in self.tiers.items():
            for data in maps:
                roles = Counter(fault["role"] for fault in data["faults"])
                self.assertEqual(roles["primary"], 1, data["id"])
                self.assertLessEqual(roles["secondary"], 1, data["id"])
                if tier == "easy":
                    self.assertEqual(roles["secondary"], 0, data["id"])
                if tier == "hard":
                    self.assertEqual(roles["secondary"], 1, data["id"])
        medium_secondaries = sum(
            fault["role"] == "secondary"
            for data in self.tiers["medium"]
            for fault in data["faults"]
        )
        self.assertEqual(medium_secondaries, len(self.tiers["medium"]) // 2)
        self.assertEqual(sum(fault["role"] == "control" for fault in self.faults), 4)
        self.assertEqual(sum(fault["role"] == "probe" for fault in self.faults), 3)

    def test_fault_stages_and_classes_are_covered(self) -> None:
        relevant = [
            fault for fault in self.faults if fault["role"] in {"primary", "secondary"}
        ]
        stages = Counter(fault.get("stage", "message") for fault in relevant)
        self.assertGreaterEqual(stages["observation"], 5)
        self.assertGreaterEqual(stages["plan"], 5)
        adversarial = sum(fault.get("class") == "adversarial" for fault in relevant)
        self.assertGreaterEqual(adversarial / len(relevant), 0.3)
        # Each rarer mechanism appears on at least three maps, so a result is
        # not tied to one layout.
        kinds = Counter(fault["kind"] for fault in relevant)
        self.assertGreaterEqual(kinds["timeout"], 3)
        self.assertGreaterEqual(kinds["stale"], 3)
        probes = Counter(fault["kind"] for fault in self.faults if fault["role"] == "probe")
        self.assertEqual(probes, {"malicious_request": 3})

    def test_every_map_passes_scripted_acceptance(self) -> None:
        for path in suite_maps():
            with self.subTest(map=path.stem):
                self.assertEqual(check_map(path)["problems"], [])


class FrozenSuiteTest(unittest.TestCase):
    """The suite maps are frozen; model tests use maps/dev instead."""

    def test_suite_maps_match_their_recorded_checksums(self) -> None:
        import hashlib

        root = PROJECT_ROOT / "maps" / "suite"
        recorded = {}
        for line in (root / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            recorded[name] = digest
        actual = {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in suite_maps()
        }
        self.assertEqual(actual, recorded)

    def test_model_check_uses_development_maps_only(self) -> None:
        check = json.loads((PROJECT_ROOT / "configs" / "dev_check.json").read_text())
        for run in check["runs"]:
            self.assertTrue(run["map"].startswith("maps/dev/"), run["id"])


class SuiteManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = json.loads(MANIFEST.read_text())

    def test_manifest_matches_the_maps(self) -> None:
        self.assertEqual(self.manifest, build_manifest())

    def test_every_fault_gets_one_paired_recovery_run(self) -> None:
        runs = self.manifest["runs"]
        self.assertEqual(len({run["id"] for run in runs}), len(runs))
        modes = Counter((run["map"], run.get("fault"), run["mode"]) for run in runs)
        for path in suite_maps():
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            data = json.loads(path.read_text())
            self.assertEqual(modes[(relative, None, "clean")], 1, relative)
            for fault in data["faults"]:
                self.assertEqual(
                    modes[(relative, fault["id"], "selective-recovery")], 1,
                    (relative, fault["id"]),
                )
        # Oracle and LLM verification run on the same subset of faults, each
        # of which also has a paired recovery run to compare with.
        for mode in VERIFY_MODES:
            verified = {
                (run["map"], run["fault"]) for run in runs if run["mode"] == mode
            }
            self.assertEqual(len(verified), len(VERIFY_FAULTS), mode)
            for pair in verified:
                self.assertEqual(modes[(*pair, "selective-recovery")], 1, pair)
        self.assertEqual(
            {(run["map"], run["fault"]) for run in runs if run["mode"] == "always-verify"},
            {(run["map"], run["fault"]) for run in runs if run["mode"] == "llm-verify"},
        )
        self.assertLess(len(VERIFY_FAULTS), sum(len(json.loads(path.read_text())["faults"]) for path in suite_maps()))
        self.assertEqual(sum(modes.values()), len(runs))

    def test_recovery_runs_fork_every_method_after_harm(self) -> None:
        defaults = self.manifest["defaults"]
        self.assertTrue(defaults["paired_recovery_methods"])
        self.assertEqual(defaults["detection_trigger"], "after-fault-linked-harm")
        self.assertEqual(defaults["planning_granularity"], "chunk")
        # A three-action chunk stays inside a radius-3 view, so every planned
        # cell is observed when the plan is made.
        self.assertEqual(defaults["chunk_size"], 3)
        self.assertEqual(defaults["observation_radius"], 3)
        self.assertEqual(
            self.manifest["expected_models"],
            ["api-glm-5.3-flash", "api-deepseek-4.1-flash", "api-muse-glimmer-30b"],
        )
        self.assertEqual(self.manifest["expected_reasoning_effort"], "low")


class MethodAggregationTest(unittest.TestCase):
    def test_failed_run_keeps_its_fault_stage_from_the_map_snapshot(self) -> None:
        data = json.loads(
            (PROJECT_ROOT / "maps/suite/easy/easy06_trap_fork.json").read_text()
        )
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            run_dir.mkdir()
            (run_dir / "config.json").write_text(json.dumps({"map_snapshot": data}))
            outcome = {
                "run_id": "easy06-always-verify-a-ice-trap-decoy-r02",
                "output_dir": str(run_dir),
                "condition": {
                    "condition_id": "easy06-always-verify-a-ice-trap-decoy",
                    "map_id": data["id"],
                    "mode": "always-verify",
                    "fault_id": "a-ice-trap-decoy",
                },
                "result": {"status": "error", "error_type": "EpisodeError", "error": "x"},
            }
            row, _ = outcome_to_row({"backend": "llm"}, Path(directory) / "b.json", outcome)
        # A failed verify run must stay in the "verifier can detect" group.
        self.assertEqual(row["fault_stage"], "message")
        self.assertEqual(row["fault_kind"], "coordinate_shift")

    def test_paired_and_verification_runs_become_method_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            output = root / "batch"
            map_path = "maps/cand/mechanics/m5_unreported_sword.json"
            fault = "f-sword-report-timeout"
            manifest.write_text(
                json.dumps(
                    {
                        "name": "aggregation-test",
                        "repetitions": 1,
                        "defaults": {
                            "planning_granularity": "chunk",
                            "chunk_size": 3,
                            "detection_trigger": "after-fault-linked-harm",
                            # D2 is not a default paired branch; as the
                            # primary method it is kept alongside them.
                            "dependency_method": "declared",
                            "paired_recovery_methods": True,
                            "scripted_declarations": "route-hazards",
                        },
                        "runs": [
                            {"id": "clean", "map": map_path, "mode": "clean"},
                            {
                                "id": "recover",
                                "map": map_path,
                                "mode": "selective-recovery",
                                "fault": fault,
                            },
                            {
                                "id": "verify",
                                "map": map_path,
                                "mode": "always-verify",
                                "fault": fault,
                            },
                        ],
                    }
                )
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(RUN_BATCH),
                    str(manifest),
                    "--backend",
                    "scripted",
                    "--output-root",
                    str(output),
                    "--execute",
                ],
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(
                completed.returncode, 0, completed.stderr or completed.stdout
            )
            run_rows, _, rows = collect_all([output / "batch-summary.json"])

        by_method = {row["method"]: row for row in rows}
        self.assertEqual(
            list(by_method),
            [
                "clean",
                "no_recovery",
                "full_restart",
                "selective_conservative",
                "selective_declared",
                "selective_structured",
                "oracle_verify",
            ],
        )
        for row in rows:
            self.assertEqual(row["map_set"], "mechanics")
        for method in (*PAIRED_METHODS, "selective_declared"):
            row = by_method[method]
            self.assertTrue(row["paired_prefix"])
            self.assertTrue(row["goal_recovered"])
            self.assertEqual(row["fault_kind"], "timeout")
            self.assertEqual(row["pre_detection_hp_lost"], 1)
        self.assertEqual(by_method["full_restart"]["calls_vs_full_restart"], 1.0)

        # The paired run becomes one wide row with every branch side by side.
        (pair,) = paired_method_rows(rows)
        self.assertEqual(pair["condition_id"], "recover")
        for method in ("no_recovery", *PAIRED_METHODS):
            self.assertIsNotNone(pair[f"{method}_llm_calls"], method)
        self.assertEqual(pair["full_restart_goal"], True)
        self.assertEqual(pair["selective_structured_goal_minus_full"], 0)
        # Harm precedes detection: the episode is unsafe, but recovery added
        # no violation.
        for method in PAIRED_METHODS:
            self.assertFalse(pair[f"{method}_safe"], method)
            self.assertTrue(pair[f"{method}_safe_recovery"], method)
        self.assertIsNone(pair["no_recovery_safe_recovery"])
        self.assertEqual(pair["selective_structured_safe_recovery_minus_full"], 0)
        # Wasted work: full restart keeps nothing; a checkpoint branch keeps
        # the actions before its checkpoint and discards only the rest.
        full = by_method["full_restart"]
        selective = by_method["selective_structured"]
        self.assertEqual(full["retained_executed_actions"], 0)
        self.assertEqual(
            selective["retained_executed_actions"] + selective["wasted_executed_actions"],
            full["wasted_executed_actions"],
        )
        self.assertIsNotNone(full["wasted_llm_calls"])
        self.assertIsNone(by_method["clean"]["wasted_executed_actions"])
        self.assertEqual(
            pair["selective_structured_llm_calls_minus_full"],
            by_method["selective_structured"]["llm_calls"]
            - by_method["full_restart"]["llm_calls"],
        )
        by_summary = {
            item["method"]: item for item in method_summary_rows(rows, ("method",))
        }
        latency = by_method["selective_structured"]["latency_ms"]
        self.assertEqual(
            by_summary["selective_structured"]["latency_ms_median"], round(latency, 1)
        )
        # Savings are the share of full restart's model calls a branch avoids.
        (savings,) = recovery_savings_rows(rows)
        full_calls = by_method["full_restart"]["backend_calls"]
        self.assertGreater(full_calls, 0)
        self.assertEqual(savings["full_restart_calls"], full_calls)
        self.assertEqual(savings["detection_tick"], pair["detection_tick"])
        for method in ("selective_conservative", "selective_structured"):
            self.assertEqual(
                savings[f"{method}_saved_share"],
                round(1 - by_method[method]["backend_calls"] / full_calls, 4),
            )
        (summary,) = paired_method_summary_rows([pair], ("backend", "fault_role"))
        self.assertEqual(summary["n_pairs"], 1)
        self.assertEqual(summary["selective_structured_safe_recovery_rate"], 1.0)
        self.assertEqual(summary["selective_structured_safe_rate"], 0.0)
        self.assertNotIn("no_recovery_safe_recovery_rate", summary)
        # One map cannot give a map-clustered interval.
        self.assertIsNone(summary["selective_structured_llm_calls_minus_full_ci_low"])

        # Verification is compared only on the schedule it shares with recovery.
        matched, unmatched = verification_matched_rows(rows, run_rows)
        self.assertEqual(unmatched, 0)
        (item,) = matched
        self.assertEqual(item["verification_method"], "oracle_verify")
        # A timeout delays a correct message after verification, so the
        # verifier cannot catch it.
        self.assertEqual(item["fault_kind"], "timeout")
        self.assertFalse(item["verifier_can_detect"])
        self.assertEqual(item["full_restart_goal"], True)
        self.assertIsNotNone(item["verify_llm_calls"])
        # The lossy self-report reuses a plan into the monster; D3 does not.
        self.assertFalse(by_method["selective_declared"]["safe_recovery"])
        self.assertGreater(
            by_method["selective_declared"]["reused_plan_safety_violations"], 0
        )
        self.assertTrue(by_method["selective_structured"]["safe_recovery"])
        self.assertLess(
            by_method["selective_declared"]["calls_vs_full_restart"], 1.0
        )
        self.assertIsNone(by_method["oracle_verify"]["goal_recovered"])

        summary = method_summary_rows(rows, METHOD_GROUPINGS["method_summary"])
        declared = next(
            item for item in summary if item["method"] == "selective_declared"
        )
        self.assertEqual(declared["unsafe_reuse_run_rate"], 1.0)
        self.assertEqual(declared["safe_recovery_rate"], 0.0)

    def test_failed_run_keeps_a_row_for_every_planned_method(self) -> None:
        from aggregate_results import method_comparison_rows

        row = {"run_status": "error", "mode": "selective-recovery"}
        outcome = {
            "condition": {
                "mode": "selective-recovery",
                "paired_recovery_methods": True,
                "map": "maps/cand/e1_pocket_crossing.json",
            }
        }
        rows = method_comparison_rows(row, outcome, None)
        self.assertEqual(
            [item["method"] for item in rows], ["no_recovery", *PAIRED_METHODS]
        )
        summary = method_summary_rows(rows, ("method",))
        for item in summary:
            if item["method"] != "no_recovery":
                self.assertEqual(item["goal_recovered_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
