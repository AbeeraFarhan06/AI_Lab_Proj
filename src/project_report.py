"""Build the semester-project report from saved, team-stamped measurements."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, PageBreak, KeepTogether)

from src.branding import team_stamp
from src.world import ROOT

OUT = ROOT / "output/pdf/semester_project_report.pdf"
RESULTS = ROOT / "results"
INK = colors.HexColor("#183047")
BLUE = colors.HexColor("#dce9f3")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


_CELL = ParagraphStyle(name="Cell", fontName="Helvetica", fontSize=8, leading=10)
_HEAD = ParagraphStyle(name="Head", parent=_CELL, fontName="Helvetica-Bold")


def _table(headers, rows, widths):
    # Paragraph cells wrap long text inside the column width.
    data = ([[Paragraph(str(x), _HEAD) for x in headers]]
            + [[Paragraph(str(x), _CELL) for x in row] for row in rows])
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), INK),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8), ("LEADING", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#9aabb8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fa")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def _metric(record, pct=False):
    if not record:
        return "n/a"
    mean = record.get("mean", record.get("rate"))
    if mean is None:
        return "n/a"
    scale = 100 if pct else 1
    if "low" in record and record.get("low") is not None:
        return f"{mean*scale:.1f} [{record['low']*scale:.1f}, {record['high']*scale:.1f}]"
    return f"{mean*scale:.1f}"


def _llm_results():
    """The LLM evaluation if it has been run with Ollama, else the offline run."""
    online = RESULTS / "experiments/llm_project_evaluation.json"
    offline = RESULTS / "experiments/llm_project_evaluation_offline.json"
    for path, label in ((online, "Qwen 3 4B (Ollama)"), (offline, "offline rule-based parser")):
        if path.exists():
            data = _read(path)
            if data.get("evaluation") == "10 plain-language control-tower requests":
                return data, label
    return None, None


def build_report(output=OUT):
    project = _read(RESULTS / "experiments/project_comparison.json")
    risk = _read(RESULTS / "experiments/bayesian_inference.json")
    game = _read(RESULTS / "logs/game_summary.json")
    settings = _read(ROOT / "config/project_settings.json")
    llm, llm_label = _llm_results()
    extension = settings["project"]
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Cover", parent=styles["Title"], fontName="Helvetica-Bold",
                              fontSize=22, leading=27, textColor=INK, alignment=TA_CENTER, spaceAfter=14))
    styles.add(ParagraphStyle(name="H", parent=styles["Heading1"], fontSize=15, leading=18,
                              textColor=INK, spaceAfter=9))
    styles.add(ParagraphStyle(name="Sub", parent=styles["Heading2"], fontSize=10.5, leading=13,
                              textColor=INK, spaceBefore=7, spaceAfter=4))
    styles.add(ParagraphStyle(name="Body2", parent=styles["BodyText"], fontSize=9.2, leading=12,
                              spaceAfter=7))
    doc = SimpleDocTemplate(str(out), pagesize=letter, rightMargin=0.62*inch,
                            leftMargin=0.62*inch, topMargin=0.65*inch, bottomMargin=0.62*inch,
                            title="Smart City Delivery Control Tower", author=team_stamp())
    story = []
    def p(text): story.append(Paragraph(text, styles["Body2"]))
    def h(text): story.append(Paragraph(text, styles["H"]))
    def sub(text): story.append(Paragraph(text, styles["Sub"]))
    def page(): story.append(PageBreak())

    fleet, parcels = extension["fleet"], extension["parcels"]
    story += [Spacer(1, 1.05*inch), Paragraph("Smart City Delivery<br/>Control Tower", styles["Cover"]),
              Paragraph(team_stamp(), styles["Body2"]), Spacer(1, .25*inch),
              Paragraph("CS-370 Artificial Intelligence | Semester Project", styles["Heading2"]),
              Paragraph(f"Instance {settings['instance_id']} | Fall 2026", styles["Body2"]),
              Spacer(1, .25*inch)]
    h("Instance")
    p("All project settings come from the instructor's generator, <b>oel_instance.py --project</b>, "
      "for our three CMS IDs. Values the instance does not give are listed as design assumptions.")
    events = ", ".join(f"slot {e['slot']}: {e['type'].replace('_', ' ')} (target {e['target']})"
                       for e in extension["disruptions"])
    caps = "; ".join(f"V{i}: {', '.join(c)}" for i, c in enumerate(fleet["vehicle_capabilities"]))
    story.append(_table(("Setting", "Value"), [
        ("Fleet, capacity", f"{fleet['vehicle_count']} vehicles, capacity {fleet['vehicle_capacity']}"),
        ("Vehicle capabilities", caps),
        ("Special parcel classes", ", ".join(parcels["special_classes"])),
        ("Parcels per day / stress test", f"{parcels['parcels_per_day']} / {parcels['stress_test_size']}"),
        ("Time slots, window width", f"{extension['schedule']['time_slots']}, {parcels['time_window_width_slots']} slots"),
        ("Charging bays", fleet["charging_bays"]),
        ("Extra risk causes, lambda", f"{', '.join(extension['risk']['additional_causes'])}; {extension['risk']['risk_factor']}"),
        ("Disruptions", events),
        ("Design: depot departures/slot", f"{fleet['depot_departures_per_slot']} (1 bay would make 147 parcels infeasible: 1 x 12 x 6 = 72)"),
        ("Design: slot travel budget", f"{extension['schedule']['slot_travel_budget']:g} cost units"),
        ("Design: toll budget/vehicle/day", extension["tolls"]["vehicle_daily_budget"]),
    ], (2.1*inch, 4.95*inch)))
    page()

    h("1. Rival Agent")
    p("Our vehicle and the interceptor move in turns inside a 7 x 7 window (radius 3) around the vehicle. "
      "Minimax and Alpha-Beta are our own code; the evaluation function has seven features (deliveries, "
      "distance to the next target, margin to the interceptor, mobility, toll budget, parcel health, travel "
      "cost) with weights tuned on seeded games. The vehicle slips with probability 0.22 and replans after every slip.")
    summary = game.get("selected_weights", {})
    win = summary.get("win_rate_wilson95", {})
    p(f"Held-out batch of {summary.get('n', 0)} games: {summary.get('wins', 0)} wins, {summary.get('draws', 0)} "
      f"draws, {summary.get('losses', 0)} losses (win rate {win.get('rate', 0):.0%}, Wilson 95% "
      f"[{win.get('low', 0):.0%}, {win.get('high', 0):.0%}]).")
    rows = []
    for key, value in sorted(game.get("pruning", {}).items(),
                             key=lambda item: (int(item[0].split("/")[0].split("_")[1]), item[0])):
        depth, ordered = key.split("/")
        rows.append((depth.replace("depth_", ""), ordered.replace("ordered_", ""),
                     _metric(value["minimax_nodes"]), _metric(value["alphabeta_nodes"]),
                     _metric(value["pruning_pct"])))
    story.append(_table(("Depth", "Move ordering", "Minimax nodes", "Alpha-Beta nodes", "Pruned %"), rows,
                        (.6*inch, 1.1*inch, 1.75*inch, 1.75*inch, 1.6*inch)))
    page()

    h("2. Fleet Scheduling")
    p("Variables: one per parcel; value (vehicle, slot). Backtracking with MRV and forward checking solves "
      "the daily instance; min-conflicts solves the stress instance. Both are our own code.")
    story.append(_table(("Rule", "Constraint"), [
        ("(a) Time window", "earliest(p) <= slot(p) <= latest(p)"),
        ("(b) Compatibility", "class(p) is in the capabilities of vehicle(p)"),
        ("(c) Capacity", f"parcels on one vehicle in one slot <= {fleet['vehicle_capacity']}"),
        ("(d) Travel time", f"closed depot tour of that trip, costed with the OEL cost(a, b), <= {extension['schedule']['slot_travel_budget']:g}"),
        ("(e) Depot", f"vehicles leaving in one slot <= {fleet['depot_departures_per_slot']} (0 during a depot outage)"),
        ("(f) Toll budget (twist)", f"tolls a vehicle pays in a day <= {extension['tolls']['vehicle_daily_budget']}"),
    ], (1.55*inch, 5.5*inch)))
    rows = []
    for r in project.get("scheduling_trials", []):
        solved = f"{r['success_runs']}/{r['runs']}"
        rows.append((r["instance"], r["method"].replace("_", " "), solved,
                     f"{r['assignments_tried']:.0f}", f"{r['runtime_seconds']:.3f}",
                     "-" if r.get("violations") is None else f"{r['violations']:.1f}"))
    story.append(_table(("Instance", "Method", "Solved", "Assignments tried", "Runtime s", "Violations left"),
                        rows, (1.0*inch, 2.3*inch, .65*inch, 1.15*inch, .9*inch, 1.0*inch)))
    p("Min-conflicts rows are means over 10 seeds. Backtracking succeeds quickly here because value "
      "ordering puts a parcel on a vehicle that already leaves in that slot, so forward checking rarely "
      "wipes out a domain. Min-conflicts with a greedy start solves the 147-parcel stress test in every "
      "seed (with an occasional restart); from a uniformly random start it stalls on the toll and depot "
      "rules, because emptying a trip needs several moves that each look no better.")
    page()

    h("3. Delivery Risk")
    exp = risk["exact_queries"]["explaining_away"]
    p("Nodes: weather, rush hour, congestion, the instance's public_event (acts on congestion) and "
      "sensor_outage (acts on the vehicle), and delivery delay. The tables are counted from 2,000 simulator "
      "runs (rival off; a run is delayed when it needs more than 83 steps, about the 90th percentile of "
      "clear off-peak runs). Exact inference uses pgmpy; rejection sampling is our own.")
    queries = risk["exact_queries"]["queries"]
    story.append(_table(("Query", "Exact probability"), [
        (f"P(delay | {', '.join(f'{k}={v}' for k, v in item['evidence'].items()) or 'nothing'})",
         f"{item['probability']:.3f}") for item in queries.values()], (5.5*inch, 1.55*inch)))
    for item in exp:
        p("Explaining away: " + item["interpretation"])
    rows = []
    for name, item in risk["exact_vs_rejection_sampling"].items():
        for n, est in item["sampling"].items():
            rows.append((name.replace("_", " "), f"{item['exact_probability']:.4f}", n,
                         est["accepted_samples"], f"{est['probability']:.4f}", f"{est['absolute_error']:.4f}"))
    story.append(_table(("Query", "Exact", "Samples", "Accepted", "Estimate", "Error"), rows,
                        (2.6*inch, .8*inch, .8*inch, .8*inch, .8*inch, .8*inch)))
    route = project.get("risk_route_comparison", {})
    p(f"Risk-aware costs: every cell's cost c becomes c(1 + {route.get('risk_factor')} x P(delay | cell)), "
      "with the day's observations as evidence and congestion left unobserved. Example (rush hour, public "
      f"event in the east corridor): P(delay) = {route.get('delay_probability', 0):.3f} inside the area and "
      f"{route.get('delay_probability_outside_area', 0):.3f} outside. The A* route "
      f"{'changes' if route.get('route_changed') else 'does not change'}: real cost "
      f"{route.get('baseline_cost')} for the plain route and {route.get('risk_route_real_cost')} for the "
      "risk-aware route, which spends fewer moves inside the event area.")
    page()

    h("4. Integrated System and Dispatcher")
    p("Daily loop (12 slots): the CSP schedules the day; at slot 3 the rival swarm gives the rival 3 extra "
      "moves, at slot 5 the depot closes for one slot, at slot 9 vehicle V0 breaks down, and each event "
      "triggers a reschedule of all undelivered parcels. Every trip is simulated with slips, fog, local "
      "traffic and the interceptor; parcels on a failed trip are rescheduled straight away.")
    summaries = project["configurations"]
    rows = []
    for name in ("C0", "C1", "C2"):
        s = summaries[name]
        rows.append((name, _metric(s["parcel_on_time_rate"], True), _metric(s["total_route_cost"]),
                     _metric(s["rival_interceptions"]), _metric(s["constraint_violations"])))
    story.append(_table(("Config", "On-time parcels %, Wilson 95%", "Route cost, mean [95% CI]",
                         "Interceptions, mean [95% CI]", "Rules broken"), rows,
                        (.55*inch, 1.75*inch, 1.6*inch, 1.6*inch, 1.55*inch)))
    p(f"{project['days']} seeded days per configuration, the same parcels, conditions and trip seeds for each.")
    if llm:
        s = llm["summary"]
        p(f"Dispatcher test ({llm_label}): {s['cases']} plain-language requests. Wrong tool: "
          f"{s['wrong_tool'] or 'none'}; invented values: {s['invented_values'] or 'none'}; wrong values: "
          f"{s['wrong_values'] or 'none'}; stopped by validation: {s['rejected_by_validation'] or 'none'}; "
          f"correct after the safeguards: {s['correct_after_safeguards']}/{s['cases']}.")
        rows = [(c["id"], c["prompt"], c["llm_tool"] or "-", "yes" if c["wrong_tool"] else "no",
                 ", ".join(c["invented_values"]) or "-",
                 "rejected" if c["rejected_by_validation"] else "ran")
                for c in llm["cases"]]
        story.append(_table(("#", "Request", "LLM tool", "Wrong", "Invented", "Result"), rows,
                            (.3*inch, 3.0*inch, .95*inch, .55*inch, 1.25*inch, .75*inch)))
        if llm_label != "Qwen 3 4B (Ollama)":
            p("<b>Note:</b> these are the offline parser's results. Run python -m src.llm.run_evaluation "
              "with Ollama to measure the LLM itself.")
    page()

    h("5. Ethics and Safeguards")
    p("If the risk model learns that some areas are often delayed, the risk-aware planner sends vehicles "
      "around them and the CSP may push their parcels to later slots, so the same neighbourhoods wait longer "
      "every day. A dispatcher that answers confidently but wrongly (for example, the wrong vehicle marked as "
      "broken) could leave parcels undelivered. Safeguards: arguments are validated before any tool runs; "
      "values the request did not state are removed and shown; the answer text is built from the tool's own "
      "numbers; the rule-based reading flags a tool choice that looks wrong; on-time rates can be compared per "
      "area; a human confirms any action that changes the real schedule.")

    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#aebdca"))
        canvas.line(.62*inch, .48*inch, 7.88*inch, .48*inch)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(INK)
        canvas.drawString(.62*inch, .31*inch, team_stamp())
        canvas.drawRightString(7.88*inch, .31*inch, f"{document.page}")
        canvas.restoreState()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out


if __name__ == "__main__":
    print(team_stamp())
    print("Saved", build_report())
