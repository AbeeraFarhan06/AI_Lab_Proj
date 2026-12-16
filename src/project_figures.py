"""Report figures for Tasks 2-4, drawn from the saved results (all stamped).

    python -m src.project_figures
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from src.branding import team_stamp  # noqa: E402
from src.risk_map import AREAS  # noqa: E402
from src.world import ROOT, load_instance  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
COLORS = {"C0": "#9aa5b1", "C1": "#4f7cac", "C2": "#2f9e77"}


def _stamp(figure):
    figure.text(0.5, -0.10, team_stamp(), ha="center", va="top", fontsize=7, color="#374151")


def _save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return path


def configuration_comparison(project):
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    panels = (("parcel_on_time_rate", "On-time parcels (%)", 100),
              ("total_route_cost", "Route cost per day", 1),
              ("rival_interceptions", "Interceptions per day", 1))
    for axis, (key, title, scale) in zip(axes, panels):
        for index, name in enumerate(("C0", "C1", "C2")):
            record = project["configurations"][name][key]
            mean = record.get("rate", record.get("mean")) * scale
            low, high = record["low"] * scale, record["high"] * scale
            axis.bar(index, mean, color=COLORS[name], width=0.6)
            axis.errorbar(index, mean, yerr=[[mean - low], [high - mean]], color="#1f2937", capsize=5)
        axis.set_xticks(range(3), ["C0", "C1", "C2"])
        axis.set_title(title, fontsize=10)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"C0/C1/C2 over {project['days']} seeded days (mean, 95% CI)", fontsize=11)
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    _stamp(figure)
    return _save(figure, "configuration_comparison.png")


def risk_routes(project):
    instance, grid, _ = load_instance()
    route = project["risk_route_comparison"]
    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    view = grid[:13, :19].astype(float)
    colors = np.array([[0.93, 0.93, 0.90], [0.80, 0.90, 0.75], [0.80, 0.70, 0.55], [0.65, 0.80, 0.92]])
    image = np.ones(view.shape + (3,)) * 0.25
    for code in range(4):
        image[view == code] = colors[code]
    axis.imshow(image, origin="upper")
    r0, r1, c0, c1 = AREAS[route.get("event_area", "east")]
    axis.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1, fill=True,
                             alpha=0.18, color="#d97706", label="public event area"))
    for key, color, label, width in (("baseline_positions", "#4f46e5", "plain cost", 3.2),
                                     ("risk_positions", "#059669", "risk-aware cost", 1.8)):
        cells = np.array(route[key])
        axis.plot(cells[:, 1], cells[:, 0], color=color, lw=width, label=label, alpha=0.9)
    depot = instance["start"]
    axis.scatter([depot[1]], [depot[0]], marker="*", s=180, color="#111827", zorder=5, label="depot")
    for number, (row, col) in enumerate(instance["delivery_stops"], start=1):
        axis.scatter([col], [row], s=90, color="#dc2626", zorder=5)
        axis.text(col + 0.3, row - 0.3, f"P{number}", fontsize=8, weight="bold")
    axis.set_title(f"Route change by risk (P(delay) {route['delay_probability']:.2f} in area, "
                   f"{route['delay_probability_outside_area']:.2f} outside)", fontsize=9)
    axis.legend(fontsize=7, loc="lower right")
    axis.set_xticks([]), axis.set_yticks([])
    _stamp(figure)
    return _save(figure, "risk_routes.png")


def _latest_trial(configuration="C2"):
    with (RESULTS / "tables/project_daily_trials.csv").open(encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["configuration"] == configuration]
    row = rows[-1]
    for key in ("schedule_assignment", "disruptions"):
        row[key] = json.loads(row[key])
    return row


def schedule_grid(settings):
    row = _latest_trial()
    slots = settings["project"]["schedule"]["time_slots"]
    vehicles = [f"V{i}" for i in range(settings["project"]["fleet"]["vehicle_count"])]
    counts = np.zeros((len(vehicles), slots))
    for item in row["schedule_assignment"]:
        counts[vehicles.index(item["vehicle_id"]), item["time_slot"]] += 1
    figure, axis = plt.subplots(figsize=(8, 2.8))
    axis.imshow(counts, cmap="Greens", vmin=0, vmax=settings["project"]["fleet"]["vehicle_capacity"])
    for (v, s), value in np.ndenumerate(counts):
        if value:
            axis.text(s, v, int(value), ha="center", va="center", fontsize=8)
    axis.set_xticks(range(slots), range(slots))
    axis.set_yticks(range(len(vehicles)), vehicles)
    axis.set_xlabel("time slot")
    axis.set_title(f"CSP schedule at slot 0, day {row['day']} (C2, before the disruptions): parcels per "
                   f"vehicle and slot; {len(row['schedule_assignment'])} parcels, rules broken: "
                   f"{row['constraint_violations']}", fontsize=8.5)
    _stamp(figure)
    return _save(figure, "schedule_grid.png")


def disruption_timeline(settings):
    row = _latest_trial()
    figure, axis = plt.subplots(figsize=(8, 2.4))
    slots = settings["project"]["schedule"]["time_slots"]
    axis.hlines(0, -0.5, slots - 0.5, color="#9ca3af")
    for event in row["disruptions"]:
        ok = event.get("reschedule_success")
        axis.scatter(event["slot"], 0, s=160, color="#2f9e77" if ok else "#dc2626", zorder=3)
        axis.text(event["slot"], 0.25, event["event"].replace("_", " "), ha="center", fontsize=8)
        axis.text(event["slot"], -0.35, f"{event['pending_parcels']} pending\nreschedule "
                  f"{'ok' if ok else 'failed'}", ha="center", fontsize=7, va="top")
    axis.set_xlim(-0.5, slots - 0.5), axis.set_ylim(-1, 0.6)
    axis.set_xticks(range(slots)), axis.set_yticks([])
    axis.set_xlabel("time slot")
    axis.set_title(f"Disruptions and reschedules, day {row['day']} (C2): "
                   f"{row['parcels_on_time']}/{row['parcels_total']} parcels on time", fontsize=9)
    axis.spines[["top", "right", "left"]].set_visible(False)
    _stamp(figure)
    return _save(figure, "disruption_timeline.png")


def llm_results():
    """(data, is_llm): the Qwen evaluation if it exists, else the offline run."""
    for name, is_llm in (("llm_project_evaluation.json", True),
                         ("llm_project_evaluation_offline.json", False)):
        path = RESULTS / "experiments" / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("evaluation") == "10 plain-language control-tower requests":
                return data, is_llm
    return None, False


def dispatcher_trace():
    """Text panel: request, chosen tool, checked arguments, validation, answer."""
    data, is_llm = llm_results()
    if data is None:
        return None
    cases = data["cases"]
    shown = [c for c in cases if c["wrong_tool"] or c["invented_values"]][:2]
    shown += [c for c in cases if c not in shown][:4 - len(shown)]
    lines = []
    for case in shown:
        lines.append(f"> {case['prompt']}")
        lines.append(f"  LLM chose: {case['llm_tool']}"
                     + ("   (wrong tool)" if case["wrong_tool"] else ""))
        lines.append(f"  LLM arguments: {json.dumps(case['llm_arguments'])[:90]}")
        if case["invented_values"]:
            lines.append(f"  removed (not in request): {json.dumps(case['invented_values'])[:80]}")
        lines.append("  validation: " + ("REJECTED - " + str(case["validation_error"])[:70]
                                         if case["rejected_by_validation"] else "passed"))
        answer = (case.get("response") or "").replace("[Offline rule-based mode: Ollama not reachable] ", "")
        answer = " ".join(answer.split())          # one line; the panel wraps it below
        for start in range(0, min(len(answer), 190), 95):
            lines.append("  " + answer[start:start + 95])
        lines.append("")
    title = ("Dispatcher trace - " + (f"{data['model']} (Ollama)" if is_llm
                                      else "OFFLINE rule-based mode"))
    figure = plt.figure(figsize=(9, 0.26 * len(lines) + 0.9))
    figure.patch.set_facecolor("#111827")
    figure.text(0.02, 0.97, title, color="#a7f3d0", fontsize=10, family="monospace", va="top",
                weight="bold")
    for index, line in enumerate(lines):
        figure.text(0.02, 0.93 - index * (0.88 / len(lines)), line, color="#e5e7eb", fontsize=8.2,
                    family="monospace", va="top")
    figure.text(0.02, 0.015, team_stamp(), color="#9ca3af", fontsize=7.5, family="monospace")
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / "dispatcher_trace.png"
    figure.savefig(path, dpi=170, facecolor=figure.get_facecolor())
    plt.close(figure)
    return path


def main():
    project = json.loads((RESULTS / "experiments/project_comparison.json").read_text(encoding="utf-8"))
    settings = json.loads((ROOT / "config/project_settings.json").read_text(encoding="utf-8"))
    paths = [configuration_comparison(project), risk_routes(project), schedule_grid(settings),
             disruption_timeline(settings)]
    trace = dispatcher_trace()
    if trace is not None:
        paths.append(trace)
    print(team_stamp())
    for path in paths:
        print("Saved", path)
    return paths


if __name__ == "__main__":
    main()
