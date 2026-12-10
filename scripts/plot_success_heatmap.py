#!/usr/bin/env python3
"""Plot the goal-reached rate of each model by map tier as heatmaps: one panel
for the clean task, one for primary faults without recovery and one for
primary faults with D3 recovery.

Reads method_summary.csv from aggregate_results.py for each model. Rates count
every planned run, so a run that stopped on a model error counts as a failure.
Qwen3-8B ran one repetition (appendix only); the other models ran three.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

SUITE = Path(__file__).resolve().parent.parent / "results" / "summaries" / "suite"
MODELS = (
    ("glm", "GLM"),
    ("deepseek", "DeepSeek"),
    ("muse", "Muse"),
    ("qwen3-8b", "Qwen3-8B (1 rep)"),
)
TIERS = (("easy", "Easy"), ("medium", "Medium"), ("hard", "Hard"))
PANELS = (
    ("No fault", "", "clean"),
    ("Primary fault, no recovery", "primary", "no_recovery"),
    ("Primary fault, D3 recovery", "primary", "selective_structured"),
)
# Sequential blue ramp (steps 100-700) of the validated reference palette.
BLUES = (
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
)
INK = "#191919"
# Qwen3-8B ran once and only for the appendix: set its row slightly apart.
ROW_OFFSET = {"qwen3-8b": 0.25}
SECONDARY_INK = "#666666"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-dir", type=Path, default=SUITE)
    parser.add_argument("--output", type=Path, default=SUITE / "success_heatmap")
    return parser.parse_args()


def read_rates(summary_dir: Path) -> dict[tuple[str, str, str], float]:
    with (summary_dir / "method_summary.csv").open(newline="") as handle:
        return {
            (row["map_set"], row["fault_role"], row["method"]): float(row["goal_reached_rate"])
            for row in csv.DictReader(handle)
            if row["goal_reached_rate"] not in ("", None)
        }


def luminance(color: str) -> float:
    channels = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)
    ]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def text_color(fill: tuple[float, float, float, float]) -> str:
    """The ink, dark or white, with the higher contrast against the cell."""
    lum = luminance(fill[:3])
    dark = (lum + 0.05) / (luminance(INK) + 0.05)
    white = 1.05 / (lum + 0.05)
    return INK if dark >= white else "white"


def main() -> int:
    args = parse_args()
    rates = {key: read_rates(args.suite_dir / key) for key, _ in MODELS}
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)

    fig, axes = plt.subplots(1, len(PANELS), figsize=(6.2, 2.5), dpi=200)
    for index, (ax, (title, role, method)) in enumerate(zip(axes, PANELS)):
        for row, (key, _) in enumerate(MODELS):
            y = row + ROW_OFFSET.get(key, 0.0)
            for col, (tier, _) in enumerate(TIERS):
                value = rates[key].get((tier, role, method))
                if value is None:
                    continue
                fill = cmap(value)
                # A 2 px surface gap between cells: inset each cell and round it.
                ax.add_patch(
                    FancyBboxPatch(
                        (col + 0.05, y + 0.05),
                        0.9,
                        0.9,
                        boxstyle="round,pad=0,rounding_size=0.06",
                        facecolor=fill,
                        edgecolor="none",
                    )
                )
                ax.text(
                    col + 0.5,
                    y + 0.5,
                    f"{100 * value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=text_color(fill),
                )
        ax.set_xlim(0, len(TIERS))
        ax.set_ylim(len(MODELS) + max(ROW_OFFSET.values()), 0)
        ax.set_aspect("equal")
        ax.set_xticks([c + 0.5 for c in range(len(TIERS))], [label for _, label in TIERS])
        ax.xaxis.tick_top()
        ax.set_yticks([r + 0.5 + ROW_OFFSET.get(key, 0.0) for r, (key, _) in enumerate(MODELS)])
        ax.set_yticklabels([label for _, label in MODELS] if index == 0 else [])
        ax.tick_params(length=0, labelsize=8, colors=SECONDARY_INK, pad=2)
        ax.set_title(title, fontsize=8.5, color=INK, pad=16)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.text(
        0.5,
        0.02,
        "Goal-reached rate; model errors count as failures.",
        ha="center",
        fontsize=7.5,
        color=SECONDARY_INK,
    )
    fig.subplots_adjust(left=0.17, right=0.99, top=0.80, bottom=0.08, wspace=0.12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(args.output.with_suffix(suffix), bbox_inches="tight")
    print(args.output.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
