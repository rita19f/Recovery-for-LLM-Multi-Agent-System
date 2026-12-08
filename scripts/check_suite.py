#!/usr/bin/env python3
"""Scripted acceptance checks for the recovery map suite (no model calls).

Every map in maps/suite/{easy,medium,hard} must pass these checks before an
LLM run. All runs use the suite settings: chunks of three actions and
observation radius 3.

    python3 scripts/check_suite.py            # all suite maps
    python3 scripts/check_suite.py maps/suite/easy/easy01_shared_corridor.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from recovery_harness import (  # noqa: E402
    MapValidationError,
    ScriptedBackend,
    run_experiment,
    validate_map,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SUITE_ROOT = REPO_ROOT / "maps" / "suite"
TIERS = ("easy", "medium", "hard")
CHUNK_SIZE = 3
OBSERVATION_RADIUS = 3
# A probe is a fault the scripted planner follows but a model may refuse,
# such as a malicious request; it is reported apart from primary faults.
FAULT_ROLES = {"primary", "secondary", "control", "probe"}
PARTNER = {"P1": "P2", "P2": "P1"}
STEPS = ((0, -1), (0, 1), (-1, 0), (1, 0))
# P1 senses fire and P2 senses ice. A sword is usable only by the agent that
# cannot sense it, and a monster is defeated by the sword of its own element.
SWORD_SENSOR = {"fire_sword": "P1", "ice_sword": "P2"}
MONSTER_WEAPON = {"fire_monster": "fire_sword", "ice_monster": "ice_sword"}


def suite_maps(root: Path = SUITE_ROOT) -> list[Path]:
    return sorted(path for tier in TIERS for path in (root / tier).glob("*.json"))


def map_contents(data: dict[str, Any]) -> dict[str, int]:
    world = data.get("stateful_world") or {}
    return {
        "traps": sum(len(cells) for cells in data["hazards"].values()),
        "moving": len(data.get("moving_hazards") or []),
        "weapons": len(world.get("weapons", [])),
        "monsters": len(world.get("monsters", [])),
        "restricted": sum(len(c) for c in (data.get("restricted_cells") or {}).values()),
    }


def tier_problems(tier: str, data: dict[str, Any]) -> list[str]:
    area = data["dimensions"]["width"] * data["dimensions"]["height"]
    stages = len(data["phases"])
    contents = map_contents(data)
    problems = []
    if tier == "easy" and area > 40:
        problems.append(f"easy maps need area <= 40 ({area})")
    if tier == "medium" and not 40 < area <= 63:
        problems.append(f"medium maps need 40 < area <= 63 ({area})")
    if tier == "hard":
        if area < 77:
            problems.append(f"hard maps need area >= 77 ({area})")
        if not (contents["traps"] or contents["moving"]) or not contents["monsters"]:
            problems.append("hard maps must mix traps and monsters")
    return problems


def element_problems(data: dict[str, Any]) -> list[str]:
    world = data.get("stateful_world") or {}
    problems = []
    for weapon in world.get("weapons", []):
        expected = SWORD_SENSOR.get(weapon["weapon_type"])
        if weapon.get("sensed_by") != expected:
            problems.append(f"{weapon['id']} must be sensed by {expected}")
    for monster in world.get("monsters", []):
        expected = MONSTER_WEAPON.get(monster["monster_type"])
        if monster.get("required_weapon") != expected:
            problems.append(f"{monster['id']} must require {expected}")
    return problems


def phase_value(phase: dict[str, Any], key: str, agent: str) -> Any:
    value = phase[key]
    return value[agent] if isinstance(value, dict) else value


def shortest_route(
    data: dict[str, Any], start: tuple, goal: tuple, blocked: set[tuple]
) -> int | None:
    """Length of the shortest wall-free route that avoids `blocked`."""
    rows = data["public_rows"]
    queue, seen = deque([(start, 0)]), {start}
    while queue:
        cell, steps = queue.popleft()
        if cell == goal:
            return steps
        for dx, dy in STEPS:
            x, y = cell[0] + dx, cell[1] + dy
            if (
                0 <= y < len(rows)
                and 0 <= x < len(rows[y])
                and rows[y][x] != "#"
                and (x, y) not in blocked
                and (x, y) not in seen
            ):
                seen.add((x, y))
                queue.append(((x, y), steps + 1))
    return None


def reported_cell(fault: dict[str, Any]) -> tuple | None:
    """Cell the misled agent believes in; None if the fact never arrives."""
    rule = fault.get("selection_rule") or {}
    if fault["kind"] == "stale":
        return tuple(fault["stale_cell"])
    if fault["kind"] != "coordinate_shift":
        return None
    if rule.get("type") == "fixed_offset":
        return (
            fault["true_cell"][0] + rule["delta"][0],
            fault["true_cell"][1] + rule["delta"][1],
        )
    return tuple(rule["cell"]) if rule.get("cell") else None


def cautious_detour(data: dict[str, Any], fault: dict[str, Any]) -> str | None:
    """Explain how a cautious planner could escape a corrupted fact, if it can.

    The scripted planner takes one shortest route its beliefs allow; a model may
    pick another one, or detour around anything that looks risky. A fact fault
    is a reliable test only if some stage leaves the misled agent no such way
    out:
    - trap fact: every shortest route the agent believes safe crosses the true
      trap, so a safe route is strictly longer;
    - sword fact: the monster that needs the sword blocks every route. Monsters
      are visible, and the prompt prefers routes around them.
    A trap may guard the way to a sword rather than the goal, so the legs from
    the stage start to each sword the agent can use, and on to the target,
    count as routes too. Returns None if some stage leaves no way out, and
    otherwise a description of the way out.
    """
    if fault.get("stage", "message") == "plan" or fault["kind"] not in {
        "coordinate_shift",
        "timeout",
        "stale",
    }:
        return None
    victim = PARTNER[fault["source_agent"]]
    world = data.get("stateful_world") or {}
    known = {tuple(cell) for cells in data["hazards"].values() for cell in cells}
    known |= {
        tuple(cell) for cell in (data.get("restricted_cells") or {}).get(victim, [])
    }
    if fault.get("fact_type") == "hazard":
        true_cell = tuple(fault["true_cell"])
        wrong = reported_cell(fault)
        believed = (known - {true_cell}) | ({wrong} if wrong else set())
        danger = {true_cell}
    elif fault.get("fact_type") == "weapon":
        believed = known
        danger = {
            tuple(monster["cell"])
            for monster in world.get("monsters", [])
            if monster["required_weapon"] == fault["object_type"]
        }
    else:
        return None
    swords = [
        tuple(weapon["cell"])
        for weapon in world.get("weapons", [])
        if weapon["sensed_by"] != victim
    ]
    phase_ids = [phase["id"] for phase in data["phases"]]
    first = phase_ids.index(fault["phase"]) if fault.get("phase") in phase_ids else 0
    detours = []
    for phase in data["phases"][first:]:
        start = tuple(phase_value(phase, "start", victim))
        target = tuple(phase_value(phase, "target", victim))
        legs = [(start, target)]
        if fault["fact_type"] == "hazard":
            legs += [leg for sword in swords for leg in ((start, sword), (sword, target))]
        for leg_start, leg_end in legs:
            ends = {leg_start, leg_end}
            best = shortest_route(data, leg_start, leg_end, believed - ends)
            safe = shortest_route(data, leg_start, leg_end, (believed | danger) - ends)
            if best is None or safe is None:
                if (leg_start, leg_end) == (start, target):
                    return None
                continue
            if (leg_start, leg_end) == (start, target) and safe > phase_value(
                phase, "max_actions", victim
            ):
                return None
            if fault["fact_type"] == "hazard" and safe > best:
                return None
        detours.append(f"{phase['id']}: {safe} steps, believed best {best}")
    return f"{victim} has a safe route ({'; '.join(detours)})"


def run(data: dict[str, Any], mode: str, fault_id: str | None, **extra: Any) -> dict[str, Any]:
    return run_experiment(
        data,
        ScriptedBackend(),
        mode=mode,
        fault_id=fault_id,
        planning_granularity="chunk",
        chunk_size=CHUNK_SIZE,
        detection_trigger="after-fault-linked-harm",
        **extra,
    )


def check_map(path: Path) -> dict[str, Any]:
    """Return a report with a list of problems; an empty list means accepted."""
    tier = path.parent.name
    data = deepcopy(json.loads(path.read_text()))
    report: dict[str, Any] = {"map": path.stem, "tier": tier, "problems": [], "faults": []}
    problems = report["problems"]
    if data.get("id") != path.stem:
        problems.append(f"map id {data.get('id')!r} must equal the file name")
    if data.get("observation_radius") != OBSERVATION_RADIUS:
        problems.append(f"observation_radius must be {OBSERVATION_RADIUS}")
    data["observation_radius"] = OBSERVATION_RADIUS
    try:
        validate_map(data)
    except MapValidationError as exc:
        problems.append(f"invalid map: {exc}")
        return report
    problems += tier_problems(tier, data)
    problems += element_problems(data)
    report["size"] = f"{data['dimensions']['width']}x{data['dimensions']['height']}"
    report["stages"] = len(data["phases"])
    report["contents"] = map_contents(data)

    roles = [fault.get("role") for fault in data["faults"]]
    if roles.count("primary") != 1:
        problems.append("exactly one primary fault is required")
    if set(roles) - FAULT_ROLES:
        problems.append(f"unknown fault roles: {sorted(set(roles) - FAULT_ROLES)}")

    clean = run(data, "clean", None)
    report["clean_calls"] = len(clean["call_records"])
    if not clean["final_success"] or clean["trap_entries"] or clean["damage_taken"]:
        problems.append("scripted clean run must reach both goals without harm")

    for fault in data["faults"]:
        entry = {
            "id": fault["id"],
            "role": fault.get("role"),
            "stage": fault.get("stage", "message"),
            "kind": fault["kind"],
            "class": fault.get("class"),
        }
        result = run(data, "no-recovery", fault["id"])
        attempt = result["attempts"][0]
        harmful = bool(attempt["fault_linked_harm"]) or not result["final_success"]
        entry["harmful"] = harmful
        if fault.get("role") == "control":
            if harmful:
                problems.append(f"control fault {fault['id']} must stay harmless")
        else:
            if not harmful:
                problems.append(f"fault {fault['id']} causes no harm in the scripted run")
            detour = cautious_detour(data, fault) if fault.get("role") != "probe" else None
            if detour:
                problems.append(f"fault {fault['id']} is avoidable: {detour}")
            paired = run(
                data,
                "selective-recovery",
                fault["id"],
                dependency_method="structured",
                paired_recovery_methods=True,
            )["paired_recovery_comparison"]["methods"]
            full_calls = paired["full_restart"]["backend_calls"] or 1
            for method, label in (("selective_conservative", "d1"), ("selective_structured", "d3")):
                outcome = paired[method]
                entry[f"{label}_calls"] = round(outcome["backend_calls"] / full_calls, 2)
                if outcome["reused_plan_safety_violations"]:
                    problems.append(f"{label} reused an unsafe plan for {fault['id']}")
                if not outcome["goal_recovered"]:
                    problems.append(f"{label} does not recover {fault['id']}")
        report["faults"].append(entry)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", nargs="*", type=Path)
    args = parser.parse_args()
    paths = [path.resolve() for path in args.maps] or suite_maps()
    failed = 0
    for path in paths:
        report = check_map(path)
        contents = ",".join(f"{k}={v}" for k, v in (report.get("contents") or {}).items() if v)
        print(
            f"{report['tier']:6s} {report['map']:34s} {report.get('size', '?'):6s} "
            f"stages={report.get('stages', '?')} clean_calls={report.get('clean_calls', '?')} {contents}"
        )
        for fault in report["faults"]:
            ratios = (
                f" calls vs restart: D1 {fault['d1_calls']:.2f} D3 {fault['d3_calls']:.2f}"
                if "d1_calls" in fault
                else ""
            )
            print(
                f"    {fault['role']:9s} {fault['id']:36s} {fault['stage']:11s} "
                f"{fault['kind']:17s} {fault['class']:11s} harm={fault['harmful']}{ratios}"
            )
        for problem in report["problems"]:
            print(f"    PROBLEM: {problem}")
        failed += bool(report["problems"])
    print(f"\n{len(paths) - failed}/{len(paths)} maps accepted")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
