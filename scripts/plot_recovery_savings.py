#!/usr/bin/env python3
"""Plot the model calls selective recovery saves against full restart, by the
tick at which the fault was detected.

Reads recovery_savings_by_detection.csv from aggregate_results.py. Each point
is one paired recovery run; a hollow point is a run whose detection fell back
to the episode outcome because no fault-linked harm occurred.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


# Categorical slots 1-2 of the validated reference palette; marker shape is the
# secondary encoding (orange is below 3:1 contrast on white).
METHODS = (
    ("selective_structured", "Selective D3 (structured)", "#257de0", "o"),
    ("selective_conservative", "Selective D1 (conservative)", "#f47230", "s"),
)
INK = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/summaries/suite/recovery_savings_by_detection.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/summaries/suite"))
    return parser.parse_args()


def points(rows: list[dict[str, str]], method: str) -> list[tuple[float, float, bool]]:
    found = []
    for row in rows:
        share, tick = row.get(f"{method}_saved_share"), row.get("detection_tick")
        if row.get("run_status") != "ok" or share in (None, "") or tick in (None, ""):
            continue
        found.append(
            (float(tick), 100 * float(share), row.get("detection_trigger_observed") == "True")
        )
    return found


def main() -> int:
    args = parse_args()
    with args.input.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    # One panel per method: the two methods often save the same share, so
    # overlaid points would hide each other.
    fig, axes = plt.subplots(1, len(METHODS), figsize=(8.0, 3.6), dpi=200, sharex=True, sharey=True)
    plotted = 0
    for ax, (method, label, color, marker) in zip(axes, METHODS):
        data = points(rows, method)
        plotted += len(data)
        for observed in (True, False):
            subset = [(x, y) for x, y, seen in data if seen is observed]
            if not subset:
                continue
            ax.scatter(
                [x for x, _ in subset],
                [y for _, y in subset],
                s=36,
                marker=marker,
                facecolors=color if observed else "white",
                edgecolors="white" if observed else color,
                linewidths=1.0 if observed else 1.5,
                alpha=0.9,
                zorder=3,
            )
        ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
        ax.set_title(label, loc="left", color="#191919", fontsize=10)
        ax.set_xlabel("Detection tick", color=INK)
        ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.tick_params(colors=INK, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
    if not plotted:
        raise SystemExit(f"no completed paired runs with model calls in {args.input}")
    axes[0].set_ylabel("Model calls saved vs full restart (%)", color=INK)
    # One legend for both panels, in neutral ink: fill shows how detection fired.
    handles = [
        Line2D([], [], linestyle="", marker="o", markersize=6, markerfacecolor=INK,
               markeredgecolor=INK, label="detected after fault-linked harm"),
        Line2D([], [], linestyle="", marker="o", markersize=6, markerfacecolor="white",
               markeredgecolor=INK, markeredgewidth=1.5,
               label="no linked harm: detected at episode outcome"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(args.output_dir / f"recovery_savings_by_detection.{suffix}")
    print(f"wrote {args.output_dir / 'recovery_savings_by_detection.png'} ({plotted} points)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
