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


def _table(headers, rows, widths):
    data = [[str(x) for x in headers]] + [[str(x) for x in row] for row in rows]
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


def build_report(output=OUT):
    project = _read(RESULTS / "experiments/project_comparison.json")
    risk = _read(RESULTS / "experiments/bayesian_inference.json")
    llm = _read(RESULTS / "experiments/llm_project_evaluation.json")
    game = _read(RESULTS / "logs/game_summary.json")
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

    story += [Spacer(1, 1.05*inch), Paragraph("Smart City Delivery<br/>Control Tower", styles["Cover"]),
              Paragraph(team_stamp(), styles["Body2"]), Spacer(1, .25*inch),
              Paragraph("CS-370 Artificial Intelligence | Semester Project", styles["Heading2"]),
              Paragraph("Instance ba0a4959 | Fall 2026", styles["Body2"]), Spacer(1, .25*inch)]
    h("Abstract")
    p("This report documents a reusable weighted-grid delivery agent extended with adversarial planning, fleet constraint solving, Bayesian delay estimation, risk-aware route costs, and a validated natural-language dispatcher. A seeded 10-day comparison evaluates planner-only C0, scheduled C1, and scheduled plus risk-aware C2. All parcel records and operational dynamics are generated classroom assumptions; results are simulations and do not describe real delivery performance.")
    sub("Project status")
    p("The repository contains the main algorithms, a runnable control tower UI, saved OEL experiments, a Bayesian network trained from simulator episodes, a four-tool local dispatcher, and this project-level runner/report. The instance provides fleet and risk settings, but does not specify the larger stress-test size; this report uses twice the generated daily parcel count as an explicit stress-test assumption.")
    story.append(_table(("Configuration", "Definition"), [
        ("C0", "OEL route planner only; all city stops in one route."),
        ("C1", "C0 plus CSP assignment of parcels to vehicles and slots."),
        ("C2", "C1 plus Bayesian delay probability and risk-adjusted terrain costs."),
    ], (1.15*inch, 5.9*inch)))
    page()

    h("1. Rival Agent")
    p("The interceptor uses alternating robot and rival turns in a local 7 by 7 window. Minimax and Alpha-Beta are implemented from scratch. The position utility combines deliveries, distance to the next target, interceptor distance, remaining toll budget, fragile health, mobility, and travel cost. Slip-aware tactical selection evaluates possible redirected moves, and execution replans after slips.")
    sub("Evaluation")
    summary = game.get("selected_weights", {})
    p(f"The saved selected-weight game batch contains {summary.get('n', 0)} seeded games: {summary.get('wins', 0)} wins, {summary.get('draws', 0)} draws, and {summary.get('losses', 0)} losses. Mean deliveries were {summary.get('mean_deliveries', 0):.2f}. Separate saved trials compare Minimax and Alpha-Beta node counts by depth and report Wilson intervals for outcomes.")
    p("The tactical policy uses fixed weights selected in a seeded experiment. This is a designed evaluation set, not a statistically representative population of rival behaviors. Rival interception is counted by the integrated simulation as an explicit outcome.")
    page()

    h("2. Fleet Scheduling")
    p("Each parcel is a variable with (vehicle, time slot) domain values. The solver applies parcel windows, class compatibility, aggregate vehicle capacity, closed-tour route feasibility, depot departures per slot, and the group twist that separates fragile and hazmat parcels on a vehicle/slot. Backtracking uses MRV and forward checking; min-conflicts is handwritten and counts candidate assignments evaluated.")
    story.append(_table(("Constraint", "Enforcement"), [
        ("Time window", "Slot stays between parcel earliest and latest."),
        ("Parcel class", "Vehicle must support the parcel class."),
        ("Capacity", "Total assigned weight in a vehicle/slot is within capacity."),
        ("Travel feasibility", "Directed UCS closed-tour cost stays within configured limit."),
        ("Depot throughput", "Distinct vehicles departing in a slot do not exceed bay limit."),
        ("Fragile separation", "Fragile and hazmat parcels cannot share a vehicle/slot."),
    ], (1.55*inch, 5.5*inch)))
    p(f"For the larger local-search case, the project generator now supplies a {project.get('stress_test_size')} parcel stress-test size; the runner repeats the generated destination and class patterns to form that instance.")
    p("The project runner records assignments tried and runtime for both methods on both instances. Min-conflicts uses randomized constrained-greedy cold starts followed by local conflict repair; it does not use the backtracking assignment as a seed. The selected final schedule feeds route grouping by assigned vehicle.")
    scheduling_rows = [(r["instance"], r["method"].replace("_", " "), r["success"],
                        r["assignments_tried"], f"{r['runtime_seconds']:.3f}")
                       for r in project.get("scheduling_trials", [])]
    story.append(_table(("Instance", "Method", "Solved", "Tried", "Runtime s"),
                        scheduling_rows, (1.15*inch, 2.35*inch, .7*inch, 1.1*inch, 1.4*inch)))
    page()

    h("3. Delivery Risk")
    p("The Bayesian network contains weather, rush hour, congestion, vehicle breakdown, road closure, and delivery delay. Its CPTs are estimated from 2,000 seeded simulator episodes. pgmpy variable elimination answers exact queries; handwritten rejection sampling is evaluated at 1,000 and 100,000 samples. Conditioning on the other observed cause lowers the posterior for the target cause, demonstrating explaining away.")
    queries = risk["exact_queries"]["queries"]
    story.append(_table(("Query", "Exact P(delay)"), [
        (name.replace("_", " "), f"{item['probability']:.3f}") for name, item in queries.items()
    ], (5.5*inch, 1.55*inch)))
    exp = risk["exact_queries"]["explaining_away"]
    p(f"Explaining away: P({exp['target_cause']} | delay, context) = {exp['probability_target_given_delay']:.3f}; after observing {exp['explaining_cause']} as well, it falls to {exp['probability_target_given_delay_and_other_cause']:.3f}.")
    slot_budget = project.get("assumptions", {}).get("slot_travel_budget_cost", 150.0)
    p(f"For C2, the planner multiplies each terrain entry cost by (1 + lambda times P(delay) times a terrain exposure coefficient). The exposure values [4.00, 0.80, 1.10, 1.20] are explicit design assumptions for road, grass, mud, and ford. They are not measured city statistics. Fleet feasibility treats weighted route-cost units as a slot-duration proxy; each closed tour must fit the configured {slot_budget:g}-unit per-slot travel budget.")
    page()

    h("4. Sampling and Risk-Aware Routes")
    p("The exact inference and rejection-sampling comparison is saved with the report artifacts for 1,000 and 100,000 proposals, including effective accepted samples and estimation error. Higher sample counts generally reduce Monte Carlo variation, while rare evidence may still produce few accepted draws.")
    p("C2 recomputes route costs using Bayesian delay evidence and the instance risk factor (lambda = 0.53). Risk-aware costs are applied to route planning; the CSP keeps its base UCS feasibility matrix so that a risk premium does not incorrectly turn the configured hard travel constraint into a different constraint.")
    route_cmp = project.get("risk_route_comparison", {})
    p(f"Rain, rush-hour, and congestion evidence gives P(delay) = {route_cmp.get('delay_probability', 0):.3f}. In this seeded city the route {'changes' if route_cmp.get('route_changed') else 'does not change'} under risk-adjusted costs; baseline cost is {route_cmp.get('baseline_cost')} and risk-aware cost is {route_cmp.get('risk_cost')}. The actual coordinates are stored in results/experiments/project_comparison.json.")
    p("CPT probabilities are learned from a simulator whose delay label includes route failure or a large step overrun. They are useful for demonstrating inference and planning integration, not calibrated forecasts.")
    page()

    h("5. Integrated Dispatcher")
    p("The desktop UI exposes four project tools: plan_route, simulate, reschedule, and query_risk. The local Qwen 3 4B model selects a tool and extracts arguments. Python validates the tool name, value ranges, and argument types before execution; returned answers are derived from tool results.")
    result = llm.get("summary", {})
    story.append(_table(("Measure", "Saved evaluation"), [
        ("Prompts completed", f"{result.get('completed_cases', 0)} / {result.get('total_cases', 0)}"),
        ("Tool selection accuracy", f"{result.get('tool_selection_accuracy', 0):.0%}"),
        ("Argument accuracy", f"{result.get('argument_accuracy', 0):.0%}"),
        ("Execution rate", f"{result.get('tool_execution_rate', 0):.0%}"),
        ("Result consistency", f"{result.get('result_consistency_rate', 0):.0%}"),
    ], (3.7*inch, 3.35*inch)))
    p("The saved evaluation covers 20 designed requests, five in each tool category. It records wrong tool choices, invented or incorrect values, execution failures, result consistency, and latency. This small set does not establish open-ended reliability.")
    p("The UI combines the map, current route and movement, rival marker, run metrics, and dispatcher. Its project snapshot panel reads the saved schedule/risk comparison and labels stale or missing results.")
    page()

    h("6. Integrated System and Experiments")
    p(f"The seeded comparison contains {project['days']} days for each configuration, with the rival {'enabled' if project.get('rival_enabled', True) else 'disabled'} throughout the trips. Each day is initialized from the project settings, and C1/C2 schedule parcels before grouping destinations by assigned vehicle. Configured disruptions trigger operational changes and fresh CSP solves between delivery waves. Vehicle breakdown removes a vehicle; power outage shifts departure windows; weather change raises route estimates.")
    summaries = project["configurations"]
    rows = []
    for name in ("C0", "C1", "C2"):
        s = summaries[name]
        rows.append((name, _metric(s["on_time_rate"], True),
                     _metric(s["total_route_cost"]), _metric(s["rival_interceptions"]),
                     _metric(s["schedule_success_rate"], True)))
    story.append(_table(("Config", "On time %, Wilson 95%", "Route cost, mean [CI]",
                         "Interceptions, mean [CI]", "Schedules %, Wilson 95%"), rows,
                        (0.65*inch, 1.45*inch, 1.65*inch, 1.55*inch, 1.55*inch)))
    p("Route cost is the total measured movement cost over the day's executed vehicle routes, including incomplete runs. Interceptions are counted from simulator outcomes. Generated parcels have varied slot windows enforced by CSP scheduling. On-time requires all planned routes to complete and the final schedule to remain feasible. The 150-unit weighted-cost budget is a planning proxy, not simulator clock time. Confidence intervals are Wilson score intervals for rates and Student-t intervals for means.")
    p("The daily runner saves raw per-day trials and aggregate summaries. `python -m src.project_control --days 10` regenerates this comparison; `python -m src.project_report` rebuilds this report after measurements are saved.")
    page()

    h("7. Dashboard, Reproduction, and Limits")
    p("The existing Tkinter dashboard shows the city map, planned and travelled routes, delivered stops, interceptor, resource metrics, seeded replay, and dispatcher. The project snapshot panel shows saved schedule success, risk probability, disruption count, and C0/C1/C2 outcomes. Every saved table, figure, and report page includes the full team stamp.")
    p("Source modules implement search, Minimax/Alpha-Beta, scheduling, Bayesian inference and rejection sampling, simulator transitions, and dispatcher validation. NetworkX and ready-made CSP/game-search solvers are not used for core algorithm implementations. The project comparison is a distinct command so its measurements can be rerun without regenerating the slower OEL study.")
    p("Known limits: generated parcels and compatibility patterns are classroom assumptions; vehicles run independent depot-launched trips and the rival restarts for each trip, so vehicle and rival state do not transfer continuously across schedule epochs. Instructor approval for the proposed group twist must be recorded externally if not already obtained.")
    page()

    h("8. Ethics, Safeguards, and Conclusion")
    p("Automated prioritization can delay deliveries to some neighborhoods when risk costs or time windows encode uneven data. A confident but incorrect dispatcher response could divert a vehicle, expose a parcel to damage, or spend limited resources. Recipients, drivers, dispatchers, and people sharing the roads are affected.")
    p("Safeguards in this prototype include evidence-labeled risk queries, explicit simulator assumptions, validation of tool arguments before execution, tool-derived results, hard route and resource constraints, and logs of simulated outcomes. A real deployment would need representative data audits across neighborhoods, uncertainty reporting, human override for high-impact choices, monitoring for disparate delay rates, and incident review before operational use.")
    p("The implementation now connects the project algorithms and produces seeded C0/C1/C2 results, while retaining visible limits around within-day rescheduling and real-world calibration. Final submission still requires the team to verify the instructor's third-twist approval and practice the live demonstration and viva.")
    sub("Reproducibility files")
    p("Raw daily trials: results/tables/project_daily_trials.csv. Project metrics: results/experiments/project_comparison.json. Bayesian data and inference: results/data and results/experiments. Dispatcher cases: results/experiments/llm_project_evaluation.json. Route, map, risk, and team details are recorded by the source runners.")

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


def main():
    print("Saved", build_report())


if __name__ == "__main__":
    main()
