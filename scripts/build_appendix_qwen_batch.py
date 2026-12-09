#!/usr/bin/env python3
"""Write the batch manifest for the appendix small-model run.

The appendix reruns the easy tier of the suite matrix (clean, paired recovery,
oracle and LLM verification runs) once with Qwen3-8B served by vLLM on our own
EC2 instance, reached through an SSH tunnel. The runs are taken from the suite
manifest unchanged, so the appendix uses the same maps, faults and defaults;
only the endpoint, model, repetitions and request timeout differ.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_suite_batch import REPO_ROOT, build_manifest


OUTPUT = REPO_ROOT / "configs" / "appendix_qwen_batch.json"
TIER = "easy"
MODEL = "Qwen/Qwen3-8B-FP8"


def build_appendix_manifest() -> dict:
    suite = build_manifest()
    prefix = f"maps/suite/{TIER}/"
    runs = [run for run in suite["runs"] if run["map"].startswith(prefix)]
    defaults = dict(suite["defaults"])
    # Thinking on one A10G streams far slower than the hosted models; a plan
    # can take several minutes, so the 180 s transport timeout would cut it.
    defaults["request_timeout"] = 900
    return {
        "name": "recovery-suite-v1-appendix-qwen3-8b-easy",
        "order_seed": suite["order_seed"],
        "description": (
            "Appendix small-model check: the easy tier of recovery-suite-v1 "
            f"({len(runs)} runs) with {MODEL} served by vLLM on one A10G, "
            "thinking on, one repetition. Maps, faults and other defaults are "
            "the suite's."
        ),
        "expected_endpoint_host": "127.0.0.1",
        "expected_models": [MODEL],
        "expected_reasoning_effort": "low",
        "repetitions": 1,
        "defaults": defaults,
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
    text = json.dumps(build_appendix_manifest(), indent=2) + "\n"
    if args.check:
        current = args.output.read_text() if args.output.exists() else ""
        if current != text:
            print(f"{args.output} is out of date; rerun {Path(__file__).name}")
            return 1
        return 0
    args.output.write_text(text)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
