"""Rebuild paper figures from the saved experiment measurements."""
import json

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.artifacts import RESULTS
from src.branding import team_stamp


def read_summary(name):
    return json.loads((RESULTS / "logs" / name).read_text(encoding="utf-8"))


def save_figure(figure, name):
    figure.text(0.5, 0.018, team_stamp(), ha="center", fontsize=7,
                color="#223753", weight="bold")
    path = RESULTS / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220)
    return path


def styled_plot(width=8, height=4):
    figure = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot()
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e1e8f0", linewidth=0.8)
    axis.set_axisbelow(True)
    return figure, axis


def build_all_figures(search, game):
    figure, axis = styled_plot()
    names = ("Manhattan", "Farthest", "MST", "No protection", "Custom")
    data = [search["configs"][f"heuristic/astar/{name}"]["nodes_expanded"]
            for name in ("manhattan", "farthest", "mst", "custom_no_protection", "custom")]
    means = np.array([row["mean"] for row in data])
    errors = [0 if row["low"] is None else row["mean"] - row["low"] for row in data]
    axis.bar(names, means, yerr=errors, capsize=4,
             color=["#8197aa", "#718ca1", "#537b96", "#859dc3", "#1e5c73"])
    axis.set_ylabel("Expanded states (mean ± 95% CI)")
    axis.set_title(f"A* heuristic comparison on {data[0]['n']} paired city crops", loc="left", weight="bold")
    figure.subplots_adjust(bottom=0.18, top=0.88)
    save_figure(figure, "heuristic_comparison.png")

    figure, axis = styled_plot()
    depths = sorted({int(key.split("/")[0].split("_")[1]) for key in game["pruning"]})
    slots = np.arange(len(depths))
    for offset, label, ordered, color in ((-0.19, "Input order", False, "#91a6bd"),
                                           (0.19, "Evaluation order", True, "#2a7280")):
        rows = [game["pruning"][f"depth_{depth}/ordered_{ordered}"]["pruning_pct"] for depth in depths]
        axis.bar(slots + offset, [row["mean"] for row in rows], width=0.36, label=label, color=color,
                 yerr=[0 if row["low"] is None else row["mean"] - row["low"] for row in rows], capsize=4)
    axis.set_xticks(slots, [f"Depth {depth}" for depth in depths])
    axis.set_ylabel("Visited nodes saved (%)")
    axis.set_title("Alpha-Beta pruning compared with Minimax", loc="left", weight="bold")
    axis.legend(frameon=False, loc="upper left")
    figure.subplots_adjust(bottom=0.18, top=0.88)
    save_figure(figure, "pruning_comparison.png")

    figure, axis = styled_plot()
    probabilities = sorted(game["outcomes"], key=float)
    positions = np.arange(len(probabilities))
    for offset, status, color in ((-0.23, "win", "#267557"), (0, "draw", "#6d839d"), (0.23, "loss", "#ad3852")):
        records = [game["outcomes"][p]["outcomes"][status] for p in probabilities]
        means = np.array([row["rate"] for row in records])
        lows = np.array([row["low"] for row in records])
        highs = np.array([row["high"] for row in records])
        axis.bar(positions + offset, means, width=0.21, label=status.title(), color=color,
                 yerr=np.maximum(0, [means - lows, highs - means]), capsize=3)
    axis.set_xticks(positions, [f"{float(p):.0%}" for p in probabilities])
    axis.set_ylim(0, 1.14)
    axis.set_xlabel("Slip probability")
    axis.set_ylabel("Outcome rate (Wilson 95% CI)")
    axis.set_title("Paired full-city interceptor games", loc="left", weight="bold")
    axis.legend(frameon=False, ncol=3, loc="upper center")
    figure.subplots_adjust(bottom=0.21, top=0.88)
    save_figure(figure, "interceptor_outcomes.png")
