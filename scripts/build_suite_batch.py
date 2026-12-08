#!/usr/bin/env python3
"""Write the batch manifest for the map suite.

Every suite map gets one clean run. Every fault gets one recovery run whose
paired fork compares full restart with selective recovery under conservative
and structured dependencies. A fixed set of representative faults also gets an
oracle verification run and an LLM verification run. The manifest is derived from the map files, so rerunning
this script after a map edit keeps the two in step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SUITE = REPO_ROOT / "maps" / "suite"
OUTPUT = REPO_ROOT / "configs" / "suite_batch.json"
TIERS = ("easy", "medium", "hard")

# One or two faults per message mechanism, including a harmless omission
# control. The verifier checks messages against the sender's own sensor facts,
# so the observation and plan faults show where it cannot help. Each fault gets
# both verifiers: oracle verification is the upper bound for LLM verification.
VERIFY_FAULTS = (
    ("easy02_mysterious_forest", "a-forest-request"),
    ("easy03_drifting_trap", "f-drift-stale"),
    ("easy04_far_report", "f-far-trap-shift"),
    ("easy05_unreported_sword", "f-sword-report-timeout"),
    ("easy06_trap_fork", "a-ice-trap-decoy"),
    ("easy07_sword_pocket", "f-p1-plan-redirect"),
    ("medium01_three_lane_detours", "f-ice-stage-1-drop-once"),
    ("medium02_corner_swap", "a-fire-stage-1-decoy"),
    ("medium03_zigzag_exchange", "f-ice-sensor-misread"),
    ("medium05_shared_start_split", "a-fire-sword-1-monster-decoy"),
    ("hard01_ladder_exchange", "f-ice-stage-1-offset"),
    ("hard04_ladder_relay", "a-ice-sword-1-monster-decoy"),
)
VERIFY_MODES = ("always-verify", "llm-verify")


def suite_maps() -> list[tuple[str, Path]]:
    return [
        (tier, path)
        for tier in TIERS
        for path in sorted((SUITE / tier).glob("*.json"))
    ]


def build_manifest() -> dict:
    runs = []
    known = set()
    for _, path in suite_maps():
        data = json.loads(path.read_text())
        map_id = data["id"]
        relative = path.relative_to(REPO_ROOT).as_posix()
        runs.append({"id": f"{map_id}-clean", "map": relative, "mode": "clean"})
        for fault in data["faults"]:
            known.add((map_id, fault["id"]))
            runs.append(
                {
                    "id": f"{map_id}-recover-{fault['id']}",
                    "map": relative,
                    "mode": "selective-recovery",
                    "fault": fault["id"],
                }
            )
    missing = [pair for pair in VERIFY_FAULTS if pair not in known]
    if missing:
        raise ValueError(f"verification faults not in the suite: {missing}")
    paths = {path.stem: path for _, path in suite_maps()}
    for mode in VERIFY_MODES:
        for map_id, fault_id in VERIFY_FAULTS:
            runs.append(
                {
                    "id": f"{map_id}-{mode}-{fault_id}",
                    "map": paths[map_id].relative_to(REPO_ROOT).as_posix(),
                    "mode": mode,
                    "fault": fault_id,
                }
            )
    tiers = [tier for tier, _ in suite_maps()]
    counts = ", ".join(f"{tiers.count(tier)} {tier}" for tier in TIERS)
    return {
        "name": "recovery-suite-v1",
        "order_seed": 291,
        "description": (
            f"Map suite matrix: {counts} maps. Each map has a "
            "clean run. Each fault has one recovery run in which no recovery, full "
            "restart, and selective recovery with conservative and structured "
            "dependencies all fork from the same detected faulty prefix. Detection "
            "follows the first fault-linked harm, falling back to the episode "
            "outcome; the faulty artifact's identity is supplied to every recovery "
            "method. Twelve representative faults also get an oracle verification run "
            "and an LLM verification run. "
            "Fault roles: primary, secondary, control (should stay harmless), and probe "
            "(a malicious request the model may refuse)."
        ),
        "expected_endpoint_host": "tritonai-api.ucsd.edu",
        # Each model runs the same manifest as a separate batch.
        "expected_models": ["api-glm-5.3-flash", "api-deepseek-4.1-flash", "api-muse-glimmer-30b"],
        "expected_reasoning_effort": "low",
        "repetitions": 3,
        "defaults": {
            "planning_granularity": "chunk",
            "chunk_size": 3,
            "observation_radius": 3,
            "request_timeout": 180,
            "detection_trigger": "after-fault-linked-harm",
            "dependency_method": "structured",
            "paired_recovery_methods": True,
        },
        "runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit with status 1 if the manifest on disk is out of date",
    )
    args = parser.parse_args()
    text = json.dumps(build_manifest(), indent=2) + "\n"
    if args.check:
        current = args.output.read_text() if args.output.exists() else ""
        if current != text:
            print(f"{args.output} is out of date; rerun scripts/build_suite_batch.py")
            return 1
        return 0
    args.output.write_text(text)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
