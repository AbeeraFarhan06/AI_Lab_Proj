"""Render the real instructor grid as a stamped, full-world reference figure.

This figure intentionally shows all terrain for inspection. It is not the
agent's fog-limited observation, which is implemented in a later phase.
"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.branding import team_stamp
from src.world import ROOT, TERRAIN_NAMES, load_instance

COLORS = ("#293646", "#e4e9ee", "#9ccba5", "#bd916f", "#79b3d6")


def build_city_figure(instance, grid, identity):
    """Return a Matplotlib Figure without opening a GUI window."""
    figure = Figure(figsize=(12, 10), facecolor="#f6f8fb")
    FigureCanvasAgg(figure)
    figure.text(0.065, 0.956, "AUTONOMOUS DELIVERY CITY", fontsize=21, weight="bold", color="#1c3048")
    figure.text(0.065, 0.922,
                f"Instance {instance['instance_id']}  |  Full-world reference map  |  Coordinates: (row, column)",
                fontsize=10, color="#526578")
    ax = figure.add_axes((0.065, 0.16, 0.63, 0.745))
    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm(np.arange(-1.5, 4.5), cmap.N)
    ax.imshow(grid, cmap=cmap, norm=norm, interpolation="nearest", origin="upper")
    rows, cols = grid.shape
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.tick_params(labelsize=7, length=0, pad=5)
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="white", alpha=0.45, linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Column", fontsize=10, labelpad=10, color="#526578")
    ax.set_ylabel("Row", fontsize=10, labelpad=10, color="#526578")
    for spine in ax.spines.values():
        spine.set_color("#bdc8d4")

    start_row, start_col = instance["start"]
    ax.scatter(start_col, start_row, marker="*", s=310, color="#f6c445",
               edgecolors="#132b43", linewidths=1.2, zorder=4)
    for number, (row, col) in enumerate(instance["delivery_stops"], 1):
        ax.scatter(col, row, s=260, color="#193b60", edgecolors="white", linewidths=1, zorder=4)
        ax.text(col, row, f"P{number}", color="white", fontsize=7.5, weight="bold",
                ha="center", va="center", zorder=5)

    side = figure.add_axes((0.745, 0.16, 0.235, 0.745))
    side.set_axis_off()
    side.text(0, 0.96, "TERRAIN / ENTRY COST", fontsize=11, weight="bold", color="#1c3048")
    handles = [Patch(facecolor=COLORS[0], label="Blocked / no entry")]
    handles.extend(Patch(facecolor=COLORS[code + 1],
                         label=f"{name.title()} / {instance['terrain_cost'][name]}")
                   for code, name in enumerate(TERRAIN_NAMES))
    side.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.025, 0.93),
                frameon=False, fontsize=10, labelspacing=0.8, handlelength=1.5)
    side.text(0, 0.64, "DEPOT", fontsize=11, weight="bold", color="#1c3048")
    side.text(0, 0.60, f"Gold star: ({start_row}, {start_col})", fontsize=10, color="#526578")
    side.text(0, 0.53, "DELIVERY STOPS", fontsize=11, weight="bold", color="#1c3048")
    for number, (row, col) in enumerate(instance["delivery_stops"], 1):
        side.text(0, 0.53 - number * 0.048, f"P{number}     ({row}, {col})", fontsize=11, color="#193b60")
    blocked = int(np.count_nonzero(grid == -1))
    side.text(0, 0.19, "GRID SUMMARY", fontsize=11, weight="bold", color="#1c3048")
    side.text(0, 0.135, f"{rows} x {cols} cells\n{blocked} blocked ({100 * blocked / grid.size:.2f}%)",
              fontsize=10, color="#526578", linespacing=1.7, va="top")
    figure.text(0.065, 0.092,
                "Reference view only: no route or rival shown. Fog, toll locations, and fragile rules are not overlaid.",
                fontsize=9, color="#526578")
    figure.text(0.5, 0.045, identity, fontsize=9, ha="center", color="#1c3048", weight="bold")
    return figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "instance.json")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    identity = team_stamp()
    print(identity)
    instance, grid, _ = load_instance(args.config)
    output = args.output or ROOT / f"results/figures/city_{instance['instance_id']}.png"
    figure = build_city_figure(instance, grid, identity)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor=figure.get_facecolor())
    figure.clear()
    print("Saved full-world reference map:", output)


if __name__ == "__main__":
    main()
