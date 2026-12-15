"""Build the IEEE-style report from saved experiments and live LLM evaluation."""
import json
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Frame, Image, Paragraph, Spacer, Table, TableStyle

from src.artifacts import RESULTS
from src.branding import team_stamp
from src.report_figures import build_all_figures, read_summary
from src.world import ROOT

OUTPUT = ROOT / "output/pdf/oel_delivery_report.pdf"
TITLE = "Autonomous Delivery Under Uncertainty and Competition"
INK = colors.HexColor("#182739")
WIDTH, HEIGHT = letter
MARGIN, GUTTER = 44, 16
CONTENT = WIDTH - 2 * MARGIN
COLUMN = (CONTENT - GUTTER) / 2
BODY = ParagraphStyle("Body", fontName="Times-Roman", fontSize=10, leading=12.4,
                      alignment=TA_JUSTIFY, spaceAfter=7, textColor=INK)
HEADING = ParagraphStyle("Heading", parent=BODY, fontName="Times-Bold", fontSize=10.5,
                         spaceBefore=7, spaceAfter=4)
CAPTION = ParagraphStyle("Caption", parent=BODY, fontSize=8.2, leading=9.6,
                         alignment=TA_CENTER, spaceAfter=3)
CELL = ParagraphStyle("Cell", parent=CAPTION, fontSize=8.4, leading=10.0, spaceAfter=0)
BIG = ParagraphStyle("Big", parent=CAPTION, fontName="Times-Bold", fontSize=23, leading=24)


def section(title, *paragraphs):
    return [Paragraph(title, HEADING)] + [Paragraph(text, BODY) for text in paragraphs]


def fmt(value, digits=1):
    return "—" if value is None else f"{value:,.{digits}f}"


def interval(record, digits=1):
    if record["mean"] is None:
        return "—"
    mean = fmt(record["mean"], digits)
    if record["low"] is None:
        return mean
    return f"{mean} [{fmt(record['low'], digits)}, {fmt(record['high'], digits)}]"


def table(caption, headings, rows, widths):
    grid = Table([[Paragraph(escape(str(value)), CELL) for value in row]
                  for row in (headings, *rows)], colWidths=widths)
    grid.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7eef6")),
        ("LINEABOVE", (0, 0), (-1, 0), 0.6, INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.4, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, INK),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fb")]),
    ]))
    return [Paragraph(caption, CAPTION), grid, Spacer(1, 3),
            Paragraph(escape(team_stamp()), CAPTION), Spacer(1, 6)]


def figure(filename, caption, width):
    image = Image(str(RESULTS / "figures" / filename))
    image.drawHeight = width * image.imageHeight / image.imageWidth
    image.drawWidth = width
    return [image, Spacer(1, 3), Paragraph(caption, CAPTION)]


class Paper:
    def __init__(self, output):
        self.canvas = Canvas(str(output), pagesize=letter)
        self.canvas.setTitle(TITLE)
        self.canvas.setAuthor(team_stamp())
        self.number = 0

    def place(self, items, x, y, width, height):
        remaining = list(items)
        frame = Frame(x, y, width, height, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        frame.addFromList(remaining, self.canvas)
        if remaining:
            raise ValueError(f"Page {self.number}: {len(remaining)} blocks overflow a {width:g} pt wide frame.")

    def page(self, title, left, right, *, bottom=None, bottom_height=0, first=False):
        self.number += 1
        canvas = self.canvas
        canvas.setFillColor(INK)
        if first:
            heading = Paragraph(TITLE, BIG)
            _, height = heading.wrap(CONTENT, 110)
            heading.drawOn(canvas, MARGIN, HEIGHT - 48 - height)
            canvas.setFont("Times-Roman", 11)
            canvas.drawCentredString(WIDTH / 2, HEIGHT - 67 - height, team_stamp())
            canvas.setFont("Times-Italic", 10)
            canvas.drawCentredString(WIDTH / 2, HEIGHT - 83 - height,
                                     "CS-370 Artificial Intelligence  |  Open Ended Lab  |  Fall 2026")
            top = HEIGHT - 103 - height
        else:
            canvas.setFont("Times-Roman", 8)
            canvas.drawString(MARGIN, HEIGHT - 30, "CS-370 OPEN ENDED LAB")
            canvas.drawRightString(WIDTH - MARGIN, HEIGHT - 30, "INSTANCE BA0A4959")
            canvas.setLineWidth(0.4)
            canvas.line(MARGIN, HEIGHT - 36, WIDTH - MARGIN, HEIGHT - 36)
            canvas.setFont("Times-Bold", 14)
            canvas.drawString(MARGIN, HEIGHT - 58, title)
            top = HEIGHT - 74
        floor = 49 + bottom_height
        self.place(left, MARGIN, floor, COLUMN, top - floor)
        self.place(right, MARGIN + COLUMN + GUTTER, floor, COLUMN, top - floor)
        if bottom:
            self.place(bottom, MARGIN, 44, CONTENT, bottom_height)
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN, 34, WIDTH - MARGIN, 34)
        canvas.setFont("Times-Roman", 8)
        canvas.drawString(MARGIN, 22, team_stamp())
        canvas.drawRightString(WIDTH - MARGIN, 22, str(self.number))
        canvas.showPage()


def build_report(output=OUTPUT):
    search = read_summary("search_summary.json")
    game = read_summary("game_summary.json")
    control = read_summary("slip_control_summary.json")
    validation_path = RESULTS / "logs/tactical_policy_validation.json"
    validation = read_summary(validation_path.name) if validation_path.is_file() else None
    cost_map = read_summary("world_benchmark.json")["benchmark"]
    build_all_figures(search, game)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    paper = Paper(output)
    full = {(row["algorithm"], row["heuristic"]): row for row in search["full_city"]}
    configs = search["configs"]
    exact = full["astar", "custom"]
    n = configs["heuristic/astar/custom"]["nodes_expanded"]["n"]
    llm_path = RESULTS / "experiments/llm_project_evaluation.json"
    llm = json.loads(llm_path.read_text(encoding="utf-8")) if llm_path.is_file() else None
    llm_summary = llm.get("summary", {}) if llm else {}
    llm_cases = llm_summary.get("completed_cases", 0)
    llm_passed = llm_summary.get("passed_cases", 0)
    llm_mean_latency = (
        sum(row.get("response_time_seconds", 0) for row in llm.get("cases", [])) / llm_cases
        if llm and llm_cases else None
    )

    paper.page("", section(
        "Abstract",
        f"We implement a delivery agent on a weighted 28 × 28 grid with five stops, partial observability, toll budgets, a fragile parcel, a competitive interceptor, and stochastic execution. Six original search algorithms share a deterministic state model. On the full city, custom A* found a route costing {exact['total_cost']:g} movement units and expanded {exact['nodes_expanded']:,} states.",
        f"We ran route comparisons on {n} generated crops and competitive episodes on held-out full-city variants. Results include unsuccessful runs, resource limits, and 95% confidence intervals. A graphical demo supports live parameter changes and movement replay.",
        "<b>Index Terms</b>—heuristic search, partial observability, adversarial planning, stochastic execution.",
    ) + section(
        "I. Introduction",
        "The agent needs one route that delivers every parcel while preserving budget and fragile integrity. The stop order is part of the search. An action can change what the agent knows, which routes remain affordable, and which choices the interceptor can exploit.",
    ), section(
        "A. Instance",
        "The generator produced instance ba0a4959. It assigned an interceptor with depth 3, a slip probability of 0.22, and fog and toll twists. The team also includes a fragile parcel. Its demonstration parameters are stored separately from the generated city.",
        "The depot is (4, 3) and the five delivery coordinates are shown in Fig. 1. Entry costs for road, grass, mud, and ford are 2, 6, 7, and 9. The grid has 141 blocked cells (17.98%). The generator used 0.175 as its obstacle-density parameter.",
    ) + section(
        "B. Evaluation scope",
        f"The source includes scenario seeds, raw measurements, the base grid, and editable rules. The local Qwen 3 4B dispatcher is integrated into the desktop UI and exposes four validated project tools. Its held-out natural-language evaluation completed {llm_cases} cases with {llm_passed} passing; mean end-to-end response time was {fmt(llm_mean_latency, 2)} seconds. Requests invoke one project tool at a time, and the benchmark is a small designed set rather than a broad robustness study.",
    ), bottom=figure("city_ba0a4959.png", "Fig. 1. Reference view of the instructor-generated city.", 345),
        bottom_height=309, first=True)

    peas = [
        ("Performance", "Deliver all five parcels intact, avoid capture, respect toll budget, and minimize movement plus protection cost."),
        ("Environment", "Weighted city, obstacles, depot, five stops, fog, toll gates, fragile P2, slipping, and a waypoint interceptor."),
        ("Actuators", "Four cardinal moves in normal or careful mode. The tactical game permits waiting."),
        ("Sensors", "Current position, resources, delivery progress, nearby terrain, and visible rival. Stop coordinates and gate fees are public."),
    ]
    paper.page("II. Agent and world model", section(
        "A. PEAS",
        "The planner minimizes travel and protection cost over feasible routes. Delivery completion, affordability, and parcel integrity constrain route feasibility. Tactical decisions also consider capture risk and future mobility.",
    ) + table("TABLE I. PEAS FOR THE DELIVERY AGENT", ("Category", "Instance-specific definition"), peas,
              (66, COLUMN - 66)) + section(
        "B. Agent type and memory",
        "The route planner is goal-based and chooses the minimum-cost feasible plan when using A*. The tactical layer is utility-based because it ranks unfinished states using deliveries, threats and resources.",
        "A simple reflex policy that chooses the cheapest nearby road can enter a dead end, spend the toll allocation before reaching a stop, or use the last parcel health crossing mud. The choice requires the delivered set, remaining resources, and what the agent has learned about the grid.",
    ), section(
        "C. Environment classification",
        "<b>Partially observable.</b> Fog reveals cells within Manhattan radius 2 in the demo. Memory retains previously seen terrain outside the current neighborhood.",
        "<b>Stochastic.</b> Movement can slip. Route planning and game search make deterministic predictions. A seeded simulator samples their outcomes.",
        "<b>Sequential and dynamic.</b> Actions change budget, integrity, delivery progress, and knowledge. The rival moves between robot turns. Terrain remains fixed during a run.",
        "<b>Discrete and multi-agent.</b> Positions, turns, resources, and actions are discrete. The rival competes with the robot's deliveries.",
    ) + section(
        "D. Terrain and observation",
        f"Both cost maps agree at every cell. Median conversion times were {fmt(cost_map['numpy_median_seconds'] * 1e6, 2)} μs for NumPy and {fmt(cost_map['loop_median_seconds'] * 1e6, 2)} μs for a Python loop. The speedup was {fmt(cost_map['speedup'], 2)}× over five rounds of 1,000 calls including validation.",
        "An observation carries unknown, blocked, and known traversable cells. The planner assigns unknown cells an optimistic terrain code. The true simulator applies the legal transition; changed planned cells trigger replanning.",
        "The demo starts with 12 toll units and two gates charging 3 and 2 per entry. Mud and ford damage undelivered P2 by one of its three health points. A careful move prevents that damage and adds three movement units.",
    ) + section(
        "E. Sense–decide–execute loop",
        "The observer records a radius-limited snapshot at the depot and after each turn. The route planner searches a fixed provisional map. The robot chooses the next route action or consults the local game when a rival is visible. Execution then returns the actual position and resources. The planner uses that updated state and knowledge for its next provisional route.",
    ) + table("TABLE II. BASE CITY TERRAIN COUNTS.", ("Terrain", "Entry cost", "Cells"),
              [("Road", 2, 259), ("Grass", 6, 192), ("Mud", 7, 126), ("Ford", 9, 66), ("Blocked", "—", 141)],
              (COLUMN - 132, 66, 66)))

    rows = []
    names = [("bfs", "none", "algorithm"), ("ucs", "none", "algorithm"), ("dls", "none", "algorithm"),
             ("ids", "none", "algorithm"), ("greedy", "custom", "algorithm"),
             ("astar", "custom", "heuristic"), ("weighted_astar", "custom", "weighted")]
    for algorithm, heuristic, group in names:
        row, crop = full[algorithm, heuristic], configs[f"{group}/{algorithm}/{heuristic}"]
        rows.append((algorithm.replace("weighted_astar", "Weighted A*").replace("astar", "A*").upper(),
                     crop["outcomes"].get("success", 0), fmt(crop["nodes_expanded"]["mean"]),
                     fmt(crop["runtime_seconds"]["mean"] * 1000), fmt(crop["peak_memory_bytes"]["mean"] / 1024),
                     fmt(crop["total_cost"]["mean"]), row["status"].replace("_", " "), fmt(row["total_cost"])))
    paper.page("III. Multi-stop route planning", section(
        "A. Search formulation",
        "State contains position, delivered stop IDs, toll balance, and fragile health. Two arrivals at the same coordinate can lead to different choices. The initial state is the depot, with no deliveries and full resources. Cardinal moves enter a neighbor in normal or careful mode.",
        "An entry is illegal at an obstacle, boundary or unaffordable gate. Legal entry pays terrain and protection cost plus any toll from the separate balance. Damage is applied before delivery. Goal states have all required stops delivered. Broken-parcel states cannot complete the goal.",
    ) + section(
        "B. Algorithms",
        "BFS uses a FIFO frontier to minimize moves. UCS prioritizes accumulated cost. Greedy selects the smallest estimated remaining cost. A* combines accumulated and estimated cost and accepts a cheaper path to a previously seen state. Weighted A* uses a main experiment weight of 2.5.",
        "DLS follows an explicit stack to a specified depth. IDS repeats DLS at increasing depths. Its current path set removes cycles and allows alternative paths to a state. These implementations share state, transitions, goal checks, and route reconstruction.",
    ), section(
        "C. Scenario design and metrics",
        f"Each method sees the same {n} seeded 5 × 5 crops of the real city. A connected component supplies a depot, three stops and a toll gate. The manifest records crop origin, terrain, seed, resources, and stop locations. The separate 28 × 28 benchmark uses the original depot and all five stops.",
        "An expansion enumerates successors. Generated count includes the root and returned transitions. Heap ties preserve insertion order. Time includes heuristic preparation and Python tracing. Peak allocation measures incremental traced Python memory, independent of the total process footprint.",
    ) + section(
        "D. Limits and intervals",
        "Crops use a 3,000-expansion and depth-16 limit. The full city uses a 12,000-expansion and depth-65 limit. The depth options apply to DLS and IDS. A cutoff leaves feasibility unresolved. Mean cost uses solved runs, so sample counts matter when comparing costs.",
        "Raw rows include observed costs, route depths, times and memory peaks. JSON summaries provide outcome fractions with Wilson 95% intervals and means with Student t 95% intervals.",
    ), bottom=table(f"TABLE III. SEARCH RESULTS. CROP MEANS USE {n} TRIALS PER CONFIGURATION.",
                    ("Algorithm", "Solved", "Expansions", "Time ms", "Peak KiB", "Crop cost",
                     "Full-city status", "Full cost"), rows, (76, 42, 65, 56, 58, 57, 112, 58)),
        bottom_height=191)

    check = search["consistency"]["custom"]
    names = ("manhattan", "farthest", "mst", "custom_no_protection", "custom")
    h_rows = []
    for name in names:
        crop = configs[f"heuristic/astar/{name}"]
        h_rows.append((name.replace("_", " "), interval(crop["nodes_expanded"]), fmt(crop["total_cost"]["mean"])))
    paper.page("IV. Heuristic design and admissibility", section(
        "A. Relaxed terrain bound",
        "Let c<sub>min</sub> be the least entry cost and q<sub>i</sub> the cost premium above it at stop i. Discount each stop entry to c<sub>min</sub>. Retain legal terrain and remove toll limits, damage, and delivery ordering. Reverse Dijkstra computes the directed relaxed cost to each stop.",
        "For a position x and undelivered set U, a subset recurrence chooses the first stop i, pays d(x,i), and solves the remaining subset from that stop. The empty subset costs zero. The directed metric can pass through additional stops, which is permitted in the relaxation.",
        "Split any feasible route at its actual deliveries. The cost of each relaxed leg is at least its shortest distance. The minimum over all permutations cannot exceed the cost under that delivery order. Each remaining stop's premium was removed from a distinct actual entry. Adding those premiums back once gives a lower bound on actual terrain cost.",
    ) + section(
        "B. Protection lower bound",
        "A reverse 0–1 search computes the minimum rough-entry count Q to the fragile stop. At health H with damage D, at most floor((H−1)/D) rough entries can go unprotected. Every additional rough entry requires a paid careful move. The terrain and protection charges are separate terms in the objective, so their summed lower bounds are admissible.",
    ), section(
        "C. Consistency",
        "Prefix the successor's relaxed covering route with the current relaxed edge. The distance triangle inequality bounds the predecessor estimate. The entry cost supplies any premium removed when a stop is delivered. Passing a stop without delivering keeps its premium in the estimate.",
        "For protection, Q(x) ≤ r + Q(x′), where r marks a rough entry. An ordinary rough move reduces the unprotected allowance by one while preserving positive health. A careful rough move can lower the needed protection by at most one and pays the associated surcharge. On intact delivery the remaining protection is zero. The two inequalities combine on a fixed map.",
        f"On the 28 × 28 base city, seeded reachable-state walks tested {check['checked']:,} nonfailure transitions per heuristic. The custom bound had {check['violations']} violations. These transitions test a fixed world. Fog discoveries can change the provisional search graph.",
    ) + section(
        "D. Comparisons",
        "The nearest and farthest Manhattan baselines scale by c<sub>min</sub>. The MST baseline adds the nearest connection and a spanning tree of Manhattan distances over outstanding stops. The custom bound exploits terrain detours, delivery premiums and fragile health.",
        "With k remaining stops, the subset recurrence stores O(k·2<super>k</super>) terminal and subset entries. Reverse shortest-path fields store O(kV) distances for V cells. This is practical for five stops. For much larger delivery lists, the simpler MST bound avoids exponential preprocessing.",
    ), bottom=table("TABLE IV. A* HEURISTIC COMPARISON ON CITY CROPS.", ("Heuristic", "Mean expansions [95% CI]",
                    "Mean solved cost"), h_rows, (155, 250, 119)), bottom_height=151)

    witness = search["weighted_suboptimal_faster_examples"][0]
    a, w = witness["astar"], witness["weighted"]
    ablation = search["ablation_expansions_saved"]
    ids, capped_astar = configs["memory_32_kib/ids/none"], configs["memory_32_kib/astar/custom"]
    paper.page("V. Search tradeoffs and ablation", section(
        "A. Protection ablation",
        f"The paired study removes the protection term while keeping the terrain bound and transition model. Across {ablation['n']} solved pairs, the mean difference (ablated minus full) was {interval(ablation, 2)} expansions. The interval contains zero, so these crops do not establish a positive mean improvement.",
        f"Both versions returned cost {exact['total_cost']:g} on the full city. The ablated estimate expanded {full['astar', 'custom_no_protection']['nodes_expanded']} states, compared with {exact['nodes_expanded']} for the full estimate. The value of the protection term depends on available health and how many rough entries are unavoidable.",
    ) + section(
        "B. Weighted A* counterexample",
        f"Crop {a['case']} is a witnessed tradeoff. A* expanded {a['nodes_expanded']} states and returned cost {a['total_cost']:g}. Weighted A* with weight {witness['weight']:g} expanded {w['nodes_expanded']} states and returned cost {w['total_cost']:g}. The gap was {witness['gap_pct']:.2f}%. The search summary contains both paths and the complete crop.",
    ), section(
        "C. IDS versus A* under 32 KiB",
        f"Under the same traced memory cap, IDS solved {ids['outcomes'].get('success', 0)}/{n} trials and A* solved {capped_astar['outcomes'].get('success', 0)}/{n}. The mean memory peaks were {fmt(ids['peak_memory_bytes']['mean']/1024)} and {fmt(capped_astar['peak_memory_bytes']['mean']/1024)} KiB respectively. A terminating allocation can briefly exceed the cap between checks.",
        f"IDS skipped a mean of {fmt(ids['path_cycles_skipped']['mean'])} current-path repeats. The algorithm adds each child to the current path before descent and removes it on backtracking. Iteration logs record the work repeated as depth increases.",
    ) + section(
        "D. Practical implications",
        "The UI defaults to custom A*. Several methods reach the configured expansion ceiling on the full city, while their shorter crop runs support comparison. Large search frontiers are explicitly bounded for the demo.",
    ) + table("TABLE V. FULL-CITY A* PROTECTION ABLATION.", ("Estimate", "Expanded", "ms", "KiB"),
              [(label, record["nodes_expanded"], fmt(record["runtime_seconds"] * 1000),
                fmt(record["peak_memory_bytes"] / 1024)) for label, record in (
                    ("Without protection", full["astar", "custom_no_protection"]), ("Custom", exact))],
              (105, 49, 49, COLUMN - 203)),
        bottom=figure("heuristic_comparison.png", "Fig. 2. Mean A* expansions on paired crops with 95% t intervals.", 435),
        bottom_height=236)

    _game_pages(paper, game, control, validation)
    _integration_page(paper)
    paper.canvas.save()
    return output


def _game_pages(paper, game, control, validation):
    profile = game["selected_weights"]
    games = game["outcomes"]
    probability = str(game["rules"]["slip"]["probability"])
    nominal = games[probability]
    n = nominal["outcomes"]["win"]["n"]
    weights = ", ".join(f"{name.replace('_', ' ')} {value:g}" for name, value in profile["weights"].items())
    rows = []
    for depth in (2, 3):
        for ordered in (False, True):
            stats = game["pruning"][f"depth_{depth}/ordered_{ordered}"]
            rows.append((depth, "Evaluation" if ordered else "Input", fmt(stats["minimax_nodes"]["mean"]),
                         fmt(stats["alphabeta_nodes"]["mean"]), interval(stats["pruning_pct"])))
    paper.page("VI. Reduced interceptor game", section(
        "A. Local game",
        "When the rival is visible and within the local 7 × 7 board, MAX chooses a delivery action and MIN moves or waits. Capture occurs when the agents occupy the same cell. Intact completion has utility +10,000. Capture or breakage has utility −10,000.",
        "The executing rival uses BFS to approach the third upcoming route cell. In the demo it moves every second round, and MIN waits on intervening rounds. An equal-speed pilot had 30 deterministic draws, so the period is configurable. The primary evaluation uses period 2 as an explicit demonstration setting.",
    ) + section(
        "B. Evaluation and tuning",
        "Seven features measure deliveries, progress distance, relative distance to the intercept waypoint, mobility, remaining budget, remaining health, and movement cost. Progress distance includes the nearest remaining stop, route waypoint, and a penalty for recent revisits. Resource and mobility terms are normalized.",
        f"Eight profiles were evaluated on {profile['n']} separate crops each. Selection prioritized wins, fewer losses, more deliveries and lower movement cost, in that order. Profile {profile['profile']} won {profile['wins']} tuning games. Its coefficients were {weights}.",
    ), section(
        "C. Minimax and Alpha-Beta",
        "Minimax alternates max and min through deterministic children. Alpha-Beta tracks a MAX lower bound and a MIN upper bound. When the bounds meet, unexplored siblings cannot improve the outcome supported by the current ancestors. Move ordering tries high scores first for MAX and low scores first for MIN.",
        "Both methods returned the same evaluation on every paired root at depths 2 and 3. Visited counts include evaluated leaves. An ordering pass also scores immediate children, so fewer visits can still come with higher runtime.",
    ) + table("TABLE VI. MEAN GAME NODES AND PRUNING.", ("Depth", "Order", "MM", "AB", "Saved % [95% CI]"),
              rows, (29, 49, 38, 38, COLUMN - 154)),
        bottom=figure("pruning_comparison.png", "Fig. 3. Alpha-Beta node savings by depth and traversal order.", 400),
        bottom_height=220)

    def wilson(stats, status):
        row = stats["outcomes"][status]
        return f"{row['count']}/{row['n']} [{row['low']:.2f}, {row['high']:.2f}]"

    rows = [(f"{float(rate):.0%}", wilson(stats, "win"), wilson(stats, "draw"), wilson(stats, "loss"),
             interval(stats["slips"]), interval(stats["replans_caused_by_slip"]))
            for rate, stats in sorted(games.items(), key=lambda item: float(item[0]))]
    paired, isolated = game["paired_extra_cost_both_win"], control["cost_difference_both_win"]
    policy_results = []
    for label, comparison in (("the original seeds", game.get("tactical_policy_comparison")),
                              ("fresh seeds", validation)):
        if comparison is None:
            continue
        before = comparison["outcomes"]["deterministic_tactics"]
        after = comparison["outcomes"]["slip_aware_tactics"]
        policy_results.append(
            f"On {comparison['count']} scenarios using {label}, wins changed from {before['win']['count']} "
            f"to {after['win']['count']}, and losses changed from {before['loss']['count']} to "
            f"{after['loss']['count']}. Both policies used the same rival cadence, spawns, game weights "
            f"and slip probability.")
    paper.page("VII. Slips, outcomes, and replanning", section(
        "A. Stochastic execution",
        "At each attempted move a slip can redirect movement uniformly among the other three directions, keeping the careful flag. A blocked redirect spends no entry cost or toll in the demo. A tactical wait does not draw a slip.",
        "When health is low enough for one rough entry to break the parcel, a normal action is upgraded to careful mode if an observed alternative direction could cause such damage. This trades the protection surcharge for lower breakage risk.",
        "After each slip the simulator observes the actual state and replans. It also replans when a planned cell is newly discovered or a tactical choice changes the route. Deterministic game search can rate an intended move safe while execution redirects it into the rival's cell or rough terrain.",
        "The execution policy uses the configured direction probabilities to score attempted moves around a visible rival. It accounts for capture on entry and after the predicted rival reply. Prediction uses the observed and optimistic belief map. Fog can change which reply the rival actually takes.",
    ) + section(
        "B. Held-out study",
        f"Each slip probability used {n} full-city variants and the same paired rival spawns and resources. Win means all deliveries. Loss means interception or breakage. Draw includes unresolved search or episode limits.",
    ), section(
        "C. Cost and outcome interpretation",
        f"At {float(probability):.0%} slip probability, the mean slip and slip-triggered replan count was {interval(nominal['slips'])}. Outcome rates and intervals appear in Table VII. The counts depend on the number of moves and early stopping.",
        f"Among full-city paired wins, the stochastic minus deterministic cost was {interval(paired)} (n={paired['n']}). The paired no-rival crop control gave {interval(isolated)} (n={isolated['n']}). Across all outcomes, early failure can make a disrupted run look cheaper even though deliveries failed.",
    ) + section(
        "D. Failure analysis",
        f"At {float(probability):.0%}, recorded reasons were {escape(', '.join(f'{k.replace(chr(95), chr(32))} {v}' for k, v in nominal['reasons'].items()))}. Repeated tactical waits can exhaust the step limit. A slip onto rough terrain can consume the last health point before replanning begins.",
    ) + (section("E. Paired tactical comparison", *policy_results) if policy_results else []),
        bottom=table("TABLE VII. OUTCOMES WITH WILSON 95% CI. EVENT COUNTS USE t INTERVALS.",
                    ("Slip p", "Win [CI]", "Draw [CI]", "Loss [CI]", "Slips", "Slip replans"), rows,
                    (48, 100, 100, 100, 88, 88))
        + figure("interceptor_outcomes.png", "Fig. 4. Outcome rates for paired interceptor games.", 355),
        bottom_height=305)


def _integration_page(paper):
    llm_path = RESULTS / "experiments/llm_project_evaluation.json"
    llm = json.loads(llm_path.read_text(encoding="utf-8")) if llm_path.is_file() else None
    llm_summary = llm.get("summary", {}) if llm else {}
    llm_cases = llm_summary.get("completed_cases", 0)
    llm_rows = llm.get("cases", []) if llm else []
    llm_mean_latency = (
        sum(row.get("response_time_seconds", 0) for row in llm_rows) / llm_cases
        if llm_cases else None
    )
    paper.page("VIII. Integration, limitations, and reflection", section(
        "A. Working demo",
        "Tkinter shows terrain and stops, a provisional route, the executed path, and the rival's position. The replay controls expose deliveries and slips over time. The window includes the names and CMS IDs of all three members.",
        "The algorithm selector, slip probability, stop-coordinate override and twist switches use the same code as the command-line demo. The program validates stop coordinates for bounds, obstacles and duplicates. A new simulation recomputes heuristic fields and observations without modifying the instructor's original files.",
        "For a viva rerun, use A* with the same seed, compare p=0.22 and p=0.50, then move P2 to (1,15) or disable its protection mechanic. Observe the actual event counts and the final outcome. Compare paired summaries to distinguish single-seed variation from typical behavior.",
    ) + section(
        "B. Reproduction and limits",
        "Run run_all.py in the virtual environment to regenerate the benchmark, scenario tables, figures, and report. The raw files retain seeds and search limits. Repeated runs can have different timings and memory measurements. A timeout near a threshold can also affect task outcomes.",
        "The demo values for gate placement, fog radius, parcel health and movement redirection are documented separately from instructor-generated data. The local adversarial game is deterministic. The execution policy then scores possible slips before moving near a visible rival.",
    ) + section(
        "C. Part D",
        f"The Ask Delivery AI panel uses a local Qwen 3 4B model to select and extract arguments for route planning, simulation, rescheduling, or Bayesian risk queries. Python validates arguments and runs the selected project tool; responses report measured tool results. In the {llm_cases}-case seeded natural-language evaluation, tool selection was {llm_summary.get('tool_selection_accuracy', 0):.0%}, argument accuracy was {llm_summary.get('argument_accuracy', 0):.0%}, tool execution rate was {llm_summary.get('tool_execution_rate', 0):.0%}, and result consistency was {llm_summary.get('result_consistency_rate', 0):.0%}. Mean response time was {fmt(llm_mean_latency, 2)} seconds. This is a project-specific functional evaluation, not evidence of general language reliability.",
    ), section(
        "D. Ethics and reflection",
        "The grid is a simulation, but a real delivery system could affect recipients, dispatchers, and people around a vehicle. A damaged parcel can deprive a recipient of a needed item. Spending unauthorized toll funds affects the dispatcher. Acting on unreliable terrain information can produce unsafe moves. Record the intended action, actual result, and the resources consumed so those outcomes can be investigated.",
        "The simulator checks legality, affordability and integrity at each transition. It updates knowledge before replanning and records unresolved outcomes. The dispatcher validates tool names and arguments before execution and returns tool-derived results; unsupported or invalid requests are rejected. Broader adversarial and open-ended language testing remains necessary before relying on a language interface beyond this classroom project.",
        "The outcomes here describe a scripted rival and a simulated grid. A physical deployment would need separate evidence on sensing errors, unexpected obstacles, fairness of competing routes, and safe fallback behavior. Unresolved decisions should remain visible and human supervision should be available where failure has material consequences.",
    ) + section(
        "References and artifacts",
        "[1] CS-370 Artificial Intelligence, <i>Autonomous Delivery Agent under Uncertainty and Competition</i>, OEL assignment handout, Fall 2026.",
        "[2] Instructor-provided oel_instance.py and generated instance ba0a4959.",
        "[3] Scenario manifests, raw trial CSVs and experiment summaries reproduced by run_all.py.",
    ))


if __name__ == "__main__":
    print(team_stamp())
    print("Saved", build_report())
