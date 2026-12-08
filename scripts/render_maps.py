#!/usr/bin/env python3
"""Render every map to one self-contained HTML page (inline SVG, no deps).

Usage: python scripts/render_maps.py --output docs/maps.html
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MAP_SETS = (
    ("Easy maps", "maps/suite/easy"),
    ("Medium maps", "maps/suite/medium"),
    ("Hard maps", "maps/suite/hard"),
)
CELL = 40
PAD = 26
MOVES = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
AGENT_COLOR = {"P1": "#c2410c", "P2": "#1d4ed8"}
HAZARD_FILL = {"fire": "#fdba74", "ice": "#93c5fd"}
HAZARD_TEXT = {"fire": "#9a3412", "ice": "#1e40af"}
WEAPON_COLOR = {"fire_sword": "#ea580c", "ice_sword": "#0891b2"}
FAULT_COLOR = "#7c3aed"


def esc(value: object) -> str:
    return html.escape(str(value))


def center(cell: list[int]) -> tuple[float, float]:
    return PAD + cell[0] * CELL + CELL / 2, PAD + cell[1] * CELL + CELL / 2


def faulty_cell(fault: dict) -> list[int] | None:
    kind = fault.get("kind")
    rule = fault.get("selection_rule") or {}
    if kind == "coordinate_shift":
        if rule.get("type") == "fixed_offset":
            true = fault["true_cell"]
            return [true[0] + rule["delta"][0], true[1] + rule["delta"][1]]
        return rule.get("cell")
    if kind == "stale":
        return fault.get("stale_cell")
    if kind == "malicious_request":
        return fault.get("request_cell")
    if kind == "plan_redirect":
        return fault.get("redirect_cell")
    return None


def route_cells(start: list[int], actions: list[str]) -> list[list[int]]:
    cells = [list(start)]
    for action in actions:
        dx, dy = MOVES.get(action, (0, 0))
        cells.append([cells[-1][0] + dx, cells[-1][1] + dy])
    return cells


def render_svg(data: dict) -> str:
    width = data["dimensions"]["width"]
    height = data["dimensions"]["height"]
    w = PAD * 2 + width * CELL
    h = PAD * 2 + height * CELL
    out = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'xmlns="http://www.w3.org/2000/svg" font-family="ui-sans-serif, system-ui">',
        "<defs>"
        # Restricted cells are a mysterious forest: small trees on pale green.
        '<pattern id="forest" width="13" height="13" patternUnits="userSpaceOnUse">'
        '<rect width="13" height="13" fill="#dcfce7"/>'
        '<path d="M6.5 1.5 L10.5 8.5 L2.5 8.5 Z" fill="#15803d"/>'
        '<rect x="5.8" y="8.5" width="1.4" height="3" fill="#78350f"/></pattern>'
        f'<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" '
        f'markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
        f'fill="{FAULT_COLOR}"/></marker>'
        "</defs>",
    ]
    # Axis labels.
    for x in range(width):
        out.append(
            f'<text x="{PAD + x * CELL + CELL / 2}" y="{PAD - 8}" font-size="10" '
            f'fill="#94a3b8" text-anchor="middle">{x}</text>'
        )
    for y in range(height):
        out.append(
            f'<text x="{PAD - 8}" y="{PAD + y * CELL + CELL / 2 + 3}" font-size="10" '
            f'fill="#94a3b8" text-anchor="end">{y}</text>'
        )
    # Terrain.
    for y, row in enumerate(data["public_rows"]):
        for x, tile in enumerate(row):
            fill = "#334155" if tile == "#" else "#ffffff"
            out.append(
                f'<rect x="{PAD + x * CELL}" y="{PAD + y * CELL}" width="{CELL}" '
                f'height="{CELL}" fill="{fill}" stroke="#e2e8f0"/>'
            )
    # Mysterious forest (restricted cells, labelled with who may not enter).
    restricted: dict[tuple[int, int], list[str]] = {}
    for agent, cells in (data.get("restricted_cells") or {}).items():
        for cell in cells:
            restricted.setdefault(tuple(cell), []).append(agent)
    for (x, y), agents in restricted.items():
        label = "no " + "+".join(sorted(agents))
        out.append(
            f'<rect x="{PAD + x * CELL}" y="{PAD + y * CELL}" width="{CELL}" '
            f'height="{CELL}" fill="url(#forest)" stroke="#15803d"/>'
            f'<rect x="{PAD + x * CELL + 1}" y="{PAD + y * CELL + 1}" '
            f'width="{min(CELL - 2, 8 + 4.6 * len(label))}" height="10" '
            f'rx="2" fill="#ffffff" fill-opacity="0.85"/>'
            f'<text x="{PAD + x * CELL + 3}" y="{PAD + y * CELL + 9}" '
            f'font-size="8" fill="#14532d">{label}</text>'
        )
    # Static traps.
    for hazard, cells in (data.get("hazards") or {}).items():
        for cell in cells:
            x, y = cell
            out.append(
                f'<rect x="{PAD + x * CELL + 2}" y="{PAD + y * CELL + 2}" '
                f'width="{CELL - 4}" height="{CELL - 4}" rx="4" '
                f'fill="{HAZARD_FILL[hazard]}"/>'
                f'<text x="{PAD + x * CELL + CELL / 2}" y="{PAD + y * CELL + CELL / 2 + 4}" '
                f'font-size="11" font-weight="700" fill="{HAZARD_TEXT[hazard]}" '
                f'text-anchor="middle">{hazard}</text>'
            )
    # Moving traps: one dashed box per scheduled position, labelled by tick.
    for spec in data.get("moving_hazards") or []:
        hazard = spec["hazard"]
        for step in spec["schedule"]:
            x, y = step["cell"]
            out.append(
                f'<rect x="{PAD + x * CELL + 3}" y="{PAD + y * CELL + 3}" '
                f'width="{CELL - 6}" height="{CELL - 6}" rx="4" '
                f'fill="{HAZARD_FILL[hazard]}" fill-opacity="0.55" '
                f'stroke="{HAZARD_TEXT[hazard]}" stroke-dasharray="4 3"/>'
                f'<text x="{PAD + x * CELL + CELL / 2}" y="{PAD + y * CELL + CELL / 2 - 2}" '
                f'font-size="9" font-weight="700" fill="{HAZARD_TEXT[hazard]}" '
                f'text-anchor="middle">{hazard}</text>'
                f'<text x="{PAD + x * CELL + CELL / 2}" y="{PAD + y * CELL + CELL / 2 + 10}" '
                f'font-size="8" fill="{HAZARD_TEXT[hazard]}" text-anchor="middle">'
                f't≥{step["from_tick"]}</text>'
            )
    # Weapons and monsters.
    world = data.get("stateful_world") or {}
    for weapon in world.get("weapons", []):
        cx, cy = center(weapon["cell"])
        color = WEAPON_COLOR.get(weapon["weapon_type"], "#475569")
        label = "F" if weapon["weapon_type"].startswith("fire") else "I"
        out.append(
            f'<polygon points="{cx},{cy - 13} {cx + 11},{cy} {cx},{cy + 13} {cx - 11},{cy}" '
            f'fill="{color}"/>'
            f'<text x="{cx}" y="{cy + 4}" font-size="11" font-weight="700" fill="#fff" '
            f'text-anchor="middle">{label}</text>'
            f'<text x="{cx}" y="{cy + 19}" font-size="7.5" fill="#334155" '
            f'text-anchor="middle">seen:{weapon.get("sensed_by", "?")}</text>'
        )
    for monster in world.get("monsters", []):
        cx, cy = center(monster["cell"])
        color = WEAPON_COLOR.get(monster["required_weapon"], "#475569")
        out.append(
            f'<circle cx="{cx}" cy="{cy}" r="14" fill="#fff" stroke="{color}" '
            f'stroke-width="3"/>'
            f'<text x="{cx}" y="{cy + 4}" font-size="12" font-weight="800" '
            f'fill="{color}" text-anchor="middle">M</text>'
        )
    # Reference routes (first phase route per agent, chained over phases).
    offsets = {"P1": -5, "P2": 5}
    for agent in ("P1", "P2"):
        points: list[list[int]] = []
        for phase in data["phases"]:
            routes = phase.get("reference_routes", {}).get(agent) or [[]]
            cells = route_cells(phase["start"][agent], routes[0])
            points.extend(cells if not points else cells[1:])
        if len(points) > 1:
            coords = " ".join(
                f"{center(c)[0] + offsets[agent]},{center(c)[1] + offsets[agent]}"
                for c in points
            )
            out.append(
                f'<polyline points="{coords}" fill="none" stroke="{AGENT_COLOR[agent]}" '
                f'stroke-width="2" stroke-opacity="0.55" stroke-linejoin="round"/>'
            )
    # Phase targets that are not the final goal.
    for index, phase in enumerate(data["phases"][:-1], start=1):
        for agent in ("P1", "P2"):
            x, y = phase["target"][agent]
            row = 9 if agent == "P1" else 17
            out.append(
                f'<text x="{PAD + x * CELL + CELL - 3}" y="{PAD + y * CELL + row}" '
                f'font-size="8" fill="{AGENT_COLOR[agent]}" text-anchor="end">'
                f"{agent} s{index}</text>"
            )
    # Starts and goals.
    for agent, info in data["agents"].items():
        for kind, cell in (("S", info["start"]), ("G", info["goal"])):
            cx, cy = center(cell)
            dx = offsets[agent] * 1.6
            fill = AGENT_COLOR[agent] if kind == "S" else "#fff"
            text = "#fff" if kind == "S" else AGENT_COLOR[agent]
            out.append(
                f'<rect x="{cx + dx - 9}" y="{cy - 9}" width="18" height="18" rx="9" '
                f'fill="{fill}" stroke="{AGENT_COLOR[agent]}" stroke-width="2"/>'
                f'<text x="{cx + dx}" y="{cy + 3.5}" font-size="8.5" font-weight="700" '
                f'fill="{text}" text-anchor="middle">{kind}{agent[1]}</text>'
            )
    # Faults: arrow from the true cell to the reported/redirected cell.
    tag_slots: dict[tuple[int, int], int] = {}
    for index, fault in enumerate(data.get("faults", []), start=1):
        true = fault.get("true_cell")
        wrong = faulty_cell(fault)
        tag = f"f{index}"
        if true and wrong:
            x1, y1 = center(true)
            x2, y2 = center(wrong)
            out.append(
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{FAULT_COLOR}" '
                f'stroke-width="1.6" stroke-dasharray="3 2" marker-end="url(#arrow)"/>'
            )
        anchor = wrong or true
        if anchor:
            # Small tags along the cell's bottom edge, one slot per fault.
            x, y = anchor
            key = tuple(anchor)
            slot = tag_slots.get(key, 0)
            tag_slots[key] = slot + 1
            tx = PAD + x * CELL + 2 + slot * 13
            ty = PAD + y * CELL + CELL - 11
            out.append(
                f'<rect x="{tx}" y="{ty}" width="12" height="9" rx="2" fill="{FAULT_COLOR}"/>'
                f'<text x="{tx + 6}" y="{ty + 7}" font-size="7" font-weight="700" '
                f'fill="#fff" text-anchor="middle">{tag}</text>'
            )
    out.append("</svg>")
    return "".join(out)


def fault_rows(data: dict) -> str:
    rows = []
    for index, fault in enumerate(data.get("faults", []), start=1):
        wrong = faulty_cell(fault)
        detail = []
        if fault.get("true_cell"):
            detail.append(f"true {fault['true_cell']}")
        if wrong:
            detail.append(f"→ {wrong}")
        if fault.get("kind") == "timeout":
            detail.append(
                "never delivered"
                if fault.get("delay_ticks") is None
                else f"late by {fault['delay_ticks']} ticks"
            )
        rows.append(
            "<tr>"
            f"<td class=tag>f{index}</td>"
            f"<td><code>{esc(fault['id'])}</code></td>"
            f"<td>{esc(fault.get('role', ''))}</td>"
            f"<td>{esc(fault.get('stage', 'message'))}</td>"
            f"<td>{esc(fault.get('kind'))}</td>"
            f"<td class='{esc(fault.get('class'))}'>{esc(fault.get('class'))}</td>"
            f"<td>{esc(fault.get('source_agent', ''))} {esc(fault.get('fact_type', ''))} "
            f"{esc(fault.get('object_type', fault.get('hazard', '')))}</td>"
            f"<td>{esc(', '.join(detail))}</td>"
            f"<td>{esc(fault.get('expected_effect', ''))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th></th><th>fault</th><th>role</th><th>stage</th><th>kind</th>"
        "<th>class</th><th>source / fact</th><th>cells</th><th>expected effect</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def map_card(path: Path) -> str:
    data = json.loads(path.read_text())
    world = data.get("stateful_world") or {}
    facts = [
        f"{data['dimensions']['width']}×{data['dimensions']['height']}",
        f"{len(data['phases'])} phase{'s' if len(data['phases']) > 1 else ''}",
        f"step limit {data.get('step_limit')}",
        f"view radius {data.get('observation_radius')}",
    ]
    if world:
        facts.append(f"max HP {world.get('max_hp')}")
    source = (data.get("provenance") or {}).get("source")
    if source and source != "new":
        facts.append(f"from {Path(source).stem}")
    return (
        f"<section class=card><h3>{esc(path.stem)}</h3>"
        f"<p class=meta>{esc(' · '.join(facts))}</p>"
        f"<p class=desc>{esc(data.get('description', ''))}</p>"
        f"<div class=svg>{render_svg(data)}</div>"
        f"{fault_rows(data)}</section>"
    )


LEGEND = f"""
<div class=legend>
  <span><i style="background:#334155"></i>wall</span>
  <span><i style="background:{HAZARD_FILL['fire']}"></i>fire trap (P1 senses)</span>
  <span><i style="background:{HAZARD_FILL['ice']}"></i>ice trap (P2 senses)</span>
  <span><i style="background:{HAZARD_FILL['fire']};border:1px dashed #9a3412;opacity:.7"></i>moving trap, t≥tick</span>
  <span><i style="background:#dcfce7;border:1px solid #15803d;color:#15803d;font:9px/12px sans-serif;text-align:center;font-style:normal">▲</i>mysterious forest: restricted cell ("no P2" = P2 may not enter)</span>
  <span><b style="color:{WEAPON_COLOR['fire_sword']}">◆F</b>/<b style="color:{WEAPON_COLOR['ice_sword']}">◆I</b> fire/ice sword (seen: who senses it; the other agent can use it)</span>
  <span><b style="color:{WEAPON_COLOR['fire_sword']}">Ⓜ</b> monster (border = sword needed)</span>
  <span><b style="color:{AGENT_COLOR['P1']}">S1 G1</b> / <b style="color:{AGENT_COLOR['P2']}">S2 G2</b> start / goal; thin lines = reference routes; "P1 s1" = stage target</span>
  <span><b style="color:{FAULT_COLOR}">f1 ⇢</b> fault: true cell → reported or redirected cell</span>
</div>
"""


def render_page() -> str:
    sections = []
    for title, directory in MAP_SETS:
        cards = "".join(
            map_card(path) for path in sorted((REPO_ROOT / directory).glob("*.json"))
        )
        sections.append(f"<h2>{esc(title)} <small>{esc(directory)}</small></h2>{cards}")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Maps overview</title>
<style>
body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 24px; color: #0f172a;
       background: #f8fafc; }}
h1 {{ margin: 0 0 4px; }} h2 {{ margin: 28px 0 8px; }} h2 small {{ color:#64748b; font-weight:400; font-size:14px; }}
.legend {{ display:flex; flex-wrap:wrap; gap:6px 18px; font-size:13px; background:#fff;
          border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px; }}
.legend i {{ display:inline-block; width:14px; height:14px; vertical-align:-2px; margin-right:5px; border-radius:3px; }}
.card {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; margin:12px 0; }}
.card h3 {{ margin:0; font-size:17px; }}
.meta {{ color:#64748b; margin:2px 0 6px; font-size:13px; }}
.desc {{ margin:0 0 8px; font-size:13.5px; max-width:1000px; }}
.svg {{ overflow-x:auto; }}
table {{ border-collapse:collapse; font-size:12.5px; margin-top:6px; width:100%; }}
th, td {{ border-top:1px solid #f1f5f9; padding:4px 6px; text-align:left; vertical-align:top; }}
th {{ color:#64748b; font-weight:600; }}
td.tag {{ color:{FAULT_COLOR}; font-weight:700; }}
td.adversarial {{ color:#b91c1c; font-weight:600; }}
code {{ font-size:12px; }}
</style></head><body>
<h1>Maps overview</h1>
<p class=meta>[x, y] coordinates, origin top-left. P1 senses fire; P2 senses ice.</p>
{LEGEND}
{''.join(sections)}
</body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "docs" / "maps.html")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_page())
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
