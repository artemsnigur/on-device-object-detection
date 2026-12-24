"""Draw docs/figures/speed_quality.png from results/comparison.csv.

Usage:
    python src/plots.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PANELS = {"poco_f6_pro": "POCO F6 Pro", "galaxy_s22": "Galaxy S22"}
HIGHLIGHT = "YOLO26n INT8 mixed"
# label offset in points and alignment, chosen so that neighbours do not collide
OFFSETS = {"Original YOLO INT8": (0, -15, "center"), "MobileNet FP32": (0, -15, "center"),
           "YOLO26n INT8 mixed": (0, -15, "center"), "YOLO26n dynamic INT8": (0, 9, "center"),
           "YOLO26n FP32": (0, 9, "center"), "YOLO11n FP32": (0, -15, "center")}


def main() -> None:
    with (ROOT / "results" / "comparison.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, (run, title) in zip(axes, PANELS.items()):
        for row in (r for r in rows if r["run"] == run):
            x, y = float(row["median_ms"]), float(row["AP50_95"])
            chosen = row["model"] == HIGHLIGHT
            ax.scatter(x, y, s=80, color=ORANGE if chosen else BLUE, edgecolor="white",
                       linewidth=1.5, zorder=3)
            dx, dy, align = OFFSETS[row["model"]]
            ax.annotate(row["model"], (x, y), textcoords="offset points", xytext=(dx, dy),
                        ha=align, fontsize=8.5, color=INK,
                        fontweight="bold" if chosen else "normal")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlim(60, 240)
        ax.set_ylim(66, 92)
        ax.set_xlabel("Median processing time per image, ms (lower is better)", fontsize=9,
                      color=MUTED)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9, colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bdbdbd")
    axes[0].set_ylabel("Test AP50:95, % (higher is better)", fontsize=9, color=MUTED)

    fig.tight_layout(w_pad=2)
    out = ROOT / "docs" / "figures" / "speed_quality.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
