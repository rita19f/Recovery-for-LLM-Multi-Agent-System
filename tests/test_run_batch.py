from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_BATCH = PROJECT_ROOT / "scripts" / "run_batch.py"


class RunBatchTest(unittest.TestCase):
    def test_selective_recovery_options_reach_child_runner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            output = root / "batch"
            manifest.write_text(
                json.dumps(
                    {
                        "name": "selective-test",
                        "repetitions": 1,
                        "defaults": {
                            "planning_granularity": "chunk",
                            "chunk_size": 3,
                            "observation_radius": 3,
                            "detection_delay_ticks": 0,
                        },
                        "runs": [
                            {
                                "id": "selective",
                                "map": "maps/dev/shared_static_traps_small.json",
                                "mode": "selective-recovery",
                                "fault": "f-ice-lower-coordinate-shift",
                                "dependency_method": "structured",
                                "paired_recovery_methods": True,
                            }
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
            summary = json.loads((output / "batch-summary.json").read_text())
            run_output = Path(summary["outcomes"][0]["output_dir"])
            config = json.loads((run_output / "config.json").read_text())
            episode = json.loads((run_output / "episode-summary.json").read_text())
            self.assertEqual(config["dependency_method"], "structured")
            self.assertTrue(config["paired_recovery_methods"])
            # The map stores radius 2; the batch default overrides it.
            self.assertEqual(config["observation_radius"], 3)
            self.assertEqual(config["map_snapshot"]["observation_radius"], 3)
            self.assertEqual(episode["observation_radius"], 3)
            self.assertEqual(summary["outcomes"][0]["condition"]["observation_radius"], 3)
            self.assertEqual(
                set(episode["paired_recovery_comparison"]["methods"]),
                {"full_restart", "selective_conservative", "selective_structured"},
            )

    def test_completed_batch_can_be_resumed_without_rerunning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            output = root / "batch"
            manifest.write_text(
                json.dumps(
                    {
                        "name": "resume-test",
                        "repetitions": 1,
                        "defaults": {
                            "planning_granularity": "chunk",
                            "chunk_size": 3,
                        },
                        "runs": [
                            {
                                "id": "clean",
                                "map": "maps/dev/shared_static_traps_small.json",
                                "mode": "clean",
                            }
                        ],
                    }
                )
            )
            first = subprocess.run(
                [
                    sys.executable,
                    str(RUN_BATCH),
                    str(manifest),
                    "--backend",
                    "dry-run",
                    "--output-root",
                    str(output),
                    "--execute",
                ],
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(first.returncode, 0, first.stderr or first.stdout)
            state = json.loads((output / "batch-state.json").read_text())
            self.assertEqual(state["status"], "complete")
            self.assertEqual(state["completed_runs"], 1)
            self.assertEqual(state["status_counts"]["ok"], 1)

            resumed = subprocess.run(
                [
                    sys.executable,
                    str(RUN_BATCH),
                    str(manifest),
                    "--backend",
                    "dry-run",
                    "--resume",
                    str(output),
                    "--execute",
                ],
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(
                resumed.returncode, 0, resumed.stderr or resumed.stdout
            )
            self.assertIn("Resuming 1/1 completed runs", resumed.stdout)
            summary = json.loads((output / "batch-summary.json").read_text())
            self.assertEqual(summary["completed_runs"], 1)
            self.assertEqual(len(summary["outcomes"]), 1)


if __name__ == "__main__":
    unittest.main()


class ResumeRetryTest(unittest.TestCase):
    def test_resume_reruns_infrastructure_failures_and_interrupted_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            output = root / "batch"
            manifest.write_text(
                json.dumps(
                    {
                        "name": "retry-test",
                        "repetitions": 1,
                        "defaults": {"planning_granularity": "chunk", "chunk_size": 3},
                        "runs": [
                            {
                                "id": run_id,
                                "map": "maps/dev/shared_static_traps_small.json",
                                "mode": "clean",
                            }
                            for run_id in ("transport", "model", "interrupted")
                        ],
                    }
                )
            )
            command = [sys.executable, str(RUN_BATCH), str(manifest), "--backend", "scripted"]
            first = subprocess.run(
                [*command, "--output-root", str(output), "--execute"],
                cwd=PROJECT_ROOT, text=True, capture_output=True, check=False,
            )
            self.assertEqual(first.returncode, 0, first.stderr or first.stdout)

            # Rewrite the checkpoint: the endpoint failed for one run, the model
            # failed another, and the third was killed mid-run.
            state_path = output / "batch-state.json"
            state = json.loads(state_path.read_text())
            by_id = {outcome["run_id"]: outcome for outcome in state["outcomes"]}
            by_id["transport-r01"]["result"] = {
                "status": "error",
                "error_type": "LLMTransportError",
                "error": "LLM endpoint returned HTTP 503: unavailable",
            }
            by_id["model-r01"]["result"] = {
                "status": "error",
                "error_type": "EpisodeError",
                "error": "plan repairs exhausted",
            }
            state["outcomes"] = [by_id["transport-r01"], by_id["model-r01"]]
            state["active_runs"] = ["interrupted-r01"]
            state["status"] = "running"
            state_path.write_text(json.dumps(state))

            resumed = subprocess.run(
                [*command, "--resume", str(output), "--execute"],
                cwd=PROJECT_ROOT, text=True, capture_output=True, check=False,
            )
            # The model failure is a result, so the batch is not all ok.
            self.assertEqual(resumed.returncode, 1, resumed.stderr)
            self.assertIn("Re-running infrastructure failure: transport-r01", resumed.stdout)
            summary = json.loads((output / "batch-summary.json").read_text())
            statuses = {o["run_id"]: o["result"]["status"] for o in summary["outcomes"]}
            self.assertEqual(
                statuses, {"transport-r01": "ok", "model-r01": "error", "interrupted-r01": "ok"}
            )
            (retried,) = summary["retried_outcomes"]
            self.assertEqual(retried["run_id"], "transport-r01")
            self.assertTrue(retried["output_dir"].endswith("transport-r01.failed-1"))
            self.assertTrue(Path(retried["output_dir"]).is_dir())
            self.assertTrue((output / "interrupted-r01.interrupted-1").is_dir())
            self.assertTrue((output / "transport-r01" / "episode-summary.json").is_file())


class ModelPinTest(unittest.TestCase):
    def test_suite_rejects_other_models_and_efforts_before_any_call(self) -> None:
        import os

        base = {
            "PATH": os.environ.get("PATH", ""),
            "LLM_PROVIDER": "tritonai",
            "TRITONAI_API_KEY": "unused-test-key",
        }
        for model, effort, message in (
            ("api-muse-glimmer-30b", "low", "LLM_MODEL in"),
            ("api-glm-5.3-flash", "high", "LLM_REASONING_EFFORT='low'"),
        ):
            with tempfile.TemporaryDirectory() as directory:
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(RUN_BATCH),
                        "configs/suite_batch.json",
                        "--backend",
                        "llm",
                        "--output-root",
                        str(Path(directory) / "batch"),
                        "--execute",
                    ],
                    cwd=PROJECT_ROOT,
                    env={**base, "LLM_MODEL": model, "LLM_REASONING_EFFORT": effort},
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn(message, completed.stderr)
                self.assertFalse((Path(directory) / "batch").exists())
