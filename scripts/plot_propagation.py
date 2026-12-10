#!/usr/bin/env python3
"""Heatmap of fault propagation in the faulty run without recovery.

Reads propagation.csv from analyze_suite.py. Each cell is the share of fired
faults that reached a propagation stage. Panel (a) splits faults by class,
panel (b) by injection stage; rows within a group are the three models.
These stages are separate judgements, not a strict funnel, so they are drawn
as cells rather than a funnel.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

MODELS = ("GLM", "DeepSeek", "Muse")
COLUMNS = (
    ("exposed_to_planner_rate", "Reached\nplanner"),
    ("route_relevant_plan_rate", "Relevant\nplan"),
    ("executed_rate", "Executed"),
    ("harm_rate", "Linked\nharm"),
    ("failure_rate", "Linked\nfailure"),
)
PANELS = (
    ("(a) By fault class", (("faulty/accidental", "Accidental"), ("faulty/adversarial", "Adversarial"))),
    ("(b) By injection stage", (("faulty/observation", "Observation"), ("faulty/message", "Message"), ("faulty/plan", "Plan"))),
)
# One-hue sequential ramp (reference blue, light to dark).
CMAP = LinearSegmentedColormap.from_list(
    "blue", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
INK = "#191919"
INK_2 = "#666666"
GROUP_GAP = 0.45


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=Path("results/analysis/propagation.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/analysis/propagation_heatmap"))
    args = parser.parse_args()
    with args.input.open(newline="") as handle:
        rows = {(row["model"], row["group"]): row for row in csv.DictReader(handle)}

    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    # Top margin per panel (titles and column headers), so cells keep one size.
    tops = (-1.45, -1.05)
    heights = [len(groups) * len(MODELS) + (len(groups) - 1) * GROUP_GAP - top for (_, groups), top in zip(PANELS, tops)]
    fig, axes = plt.subplots(
        2, 1, figsize=(3.4, 0.205 * sum(heights)), gridspec_kw={"height_ratios": heights, "hspace": 0.0}
    )
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    # x units are cells: group label, model label, cells, then the n column.
    group_x, model_x, n_x, right = -3.2, -1.38, len(COLUMNS) + 0.15, len(COLUMNS) + 0.75
    for panel, (ax, (title, groups)) in enumerate(zip(axes, PANELS)):
        y = 0.0
        for group, group_label in groups:
            for index, model in enumerate(MODELS):
                row = rows[(model, group)]
                for x, (field, _) in enumerate(COLUMNS):
                    value = float(row[field])
                    ax.add_patch(Rectangle((x, y), 1, 1, facecolor=CMAP(value), edgecolor="white", linewidth=1.5))
                    ax.text(x + 0.5, y + 0.5, f"{100 * value:.0f}", ha="center", va="center",
                            color="white" if value >= 0.62 else INK, fontsize=6.5)
                if index == 0:
                    ax.text(group_x, y + 0.5, group_label, ha="left", va="center", color=INK, fontsize=6.5, fontweight="bold")
                ax.text(model_x, y + 0.5, model, ha="left", va="center", color=INK, fontsize=6.5)
                ax.text(n_x, y + 0.5, row["fired"], ha="left", va="center", color=INK_2, fontsize=6)
                y += 1
            y += GROUP_GAP
        ax.set_xlim(group_x, right)
        ax.set_ylim(y - GROUP_GAP, tops[panel])
        ax.axis("off")
        ax.text(group_x, -1.0 if panel == 0 else -0.3, title, ha="left", va="bottom", color=INK, fontsize=7, fontweight="bold")
        if panel == 0:
            for x, (_, label) in enumerate(COLUMNS):
                ax.text(x + 0.5, -0.12, label, ha="center", va="bottom", color=INK_2, fontsize=5.8, linespacing=1.0)
            ax.text(n_x, -0.12, "n", ha="left", va="bottom", color=INK_2, fontsize=5.8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(args.output.with_suffix(suffix), dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {args.output}.pdf and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
