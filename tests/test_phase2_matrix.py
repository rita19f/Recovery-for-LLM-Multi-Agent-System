"""Checks for the Phase 2 matrix and its per-method aggregation."""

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
)


MANIFEST = PROJECT_ROOT / "configs" / "phase2_batch.json"
RUN_BATCH = PROJECT_ROOT / "scripts" / "run_batch.py"
MAP_DIRS = ("maps/evaluation", "maps/mechanics")


class Phase2ManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = json.loads(MANIFEST.read_text())

    def test_every_fault_gets_paired_recovery_and_both_verifiers(self) -> None:
        runs = self.manifest["runs"]
        self.assertEqual(len({run["id"] for run in runs}), len(runs))
        modes = Counter(
            (run["map"], run.get("fault"), run["mode"]) for run in runs
        )
        for directory in MAP_DIRS:
            for path in sorted((PROJECT_ROOT / directory).glob("*.json")):
                relative = f"{directory}/{path.name}"
                data = json.loads(path.read_text())
                self.assertEqual(modes[(relative, None, "clean")], 1, relative)
                for fault in data["faults"]:
                    for mode in ("selective-recovery", "always-verify", "llm-verify"):
                        self.assertEqual(
                            modes[(relative, fault["id"], mode)],
                            1,
                            (relative, fault["id"], mode),
                        )
        self.assertEqual(
            sum(count for count in modes.values()), len(runs)
        )

    def test_recovery_runs_fork_every_method_after_harm(self) -> None:
        defaults = self.manifest["defaults"]
        self.assertTrue(defaults["paired_recovery_methods"])
        self.assertEqual(defaults["detection_trigger"], "after-fault-linked-harm")
        self.assertEqual(defaults["planning_granularity"], "chunk")


class MethodAggregationTest(unittest.TestCase):
    def test_paired_and_verification_runs_become_method_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            output = root / "batch"
            map_path = "maps/mechanics/m5_unreported_sword.json"
            fault = "f-sword-report-timeout"
            manifest.write_text(
                json.dumps(
                    {
                        "name": "phase2-aggregation-test",
                        "repetitions": 1,
                        "defaults": {
                            "planning_granularity": "chunk",
                            "chunk_size": 3,
                            "detection_trigger": "after-fault-linked-harm",
                            "dependency_method": "structured",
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
            _, _, rows = collect_all([output / "batch-summary.json"])

        by_method = {row["method"]: row for row in rows}
        self.assertEqual(
            list(by_method),
            ["clean", "no_recovery", *PAIRED_METHODS, "oracle_verify"],
        )
        for row in rows:
            self.assertEqual(row["map_set"], "mechanics")
        for method in PAIRED_METHODS:
            row = by_method[method]
            self.assertTrue(row["paired_prefix"])
            self.assertTrue(row["goal_recovered"])
            self.assertEqual(row["fault_kind"], "timeout")
            self.assertEqual(row["pre_detection_hp_lost"], 1)
        self.assertEqual(by_method["full_restart"]["calls_vs_full_restart"], 1.0)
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
                "map": "maps/evaluation/e1_pocket_crossing.json",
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
