"""Build the plain-English Autonomous Delivery Lab study guide."""

from html import escape
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable, Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from src.branding import team_stamp
from src.demo import run_demo
from src.world import ROOT


OUTPUT = ROOT / "output/pdf/autonomous_delivery_lab_study_guide.pdf"
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 43
WIDTH = PAGE_WIDTH - 2 * MARGIN - 12
INK = colors.HexColor("#221a37")
SUBTLE = colors.HexColor("#51476a")
PURPLE = colors.HexColor("#6939b7")
TEAL = colors.HexColor("#17717c")
LINE = colors.HexColor("#ded5e9")
SOFT = colors.HexColor("#f4eefb")


def setup_font():
    fonts = Path("C:/Windows/Fonts")
    if (fonts / "calibri.ttf").is_file() and (fonts / "calibrib.ttf").is_file():
        pdfmetrics.registerFont(TTFont("Guide", str(fonts / "calibri.ttf")))
        pdfmetrics.registerFont(TTFont("GuideBold", str(fonts / "calibrib.ttf")))
        pdfmetrics.registerFontFamily("Guide", normal="Guide", bold="GuideBold",
                                      italic="Guide", boldItalic="GuideBold")
        return "Guide", "GuideBold"
    return "Helvetica", "Helvetica-Bold"


FONT, BOLD = setup_font()
BODY = ParagraphStyle("Guide body", fontName=FONT, fontSize=11.8, leading=16.5,
                      textColor=INK, spaceAfter=8, alignment=TA_LEFT)
SUB = ParagraphStyle("Guide sub", parent=BODY, fontName=BOLD, fontSize=13.7,
                     leading=17, textColor=PURPLE, spaceBefore=5, spaceAfter=5, keepWithNext=True)
KICKER = ParagraphStyle("Guide kicker", parent=BODY, fontName=BOLD, textColor=TEAL,
                        fontSize=10, leading=13, spaceAfter=5)
TITLE = ParagraphStyle("Guide title", parent=BODY, fontName=BOLD, fontSize=27, leading=30,
                       spaceAfter=10, keepWithNext=True)
COVER = ParagraphStyle("Guide cover", parent=TITLE, fontSize=38, leading=40, spaceAfter=14)
LEAD = ParagraphStyle("Guide lead", parent=BODY, fontSize=13.8, leading=18,
                      textColor=SUBTLE, spaceAfter=14, keepWithNext=True)
SMALL = ParagraphStyle("Guide small", parent=BODY, fontSize=9.2, leading=12, textColor=SUBTLE,
                       spaceAfter=5)
CELL = ParagraphStyle("Guide cell", parent=BODY, fontSize=10.6, leading=13.5, spaceAfter=0)
CELL_HEADER = ParagraphStyle("Guide cell head", parent=CELL, fontName=BOLD, textColor=colors.white)
MONO = ParagraphStyle("Guide commands", parent=CELL, fontName="Courier", fontSize=8.8, leading=13)

CHAPTERS = [
    "The project in one picture", "The city, cells and costs", "State, actions and goals",
    "Fog, tolls and the fragile parcel", "PEAS and the kind of AI agent",
    "BFS, UCS, DLS and IDS", "Greedy, A* and Weighted A*", "The custom heuristic",
    "What the search experiments showed", "The interceptor rival", "Minimax and Alpha-Beta",
    "Slips and the full turn cycle", "Choosing a better rival policy",
    "Where the results come from", "Using the dashboard", "A real delivery run, step by step",
    "The language-model dispatcher", "Evaluation and submission readiness",
    "Glossary and viva answers", "Commands and evidence map",
]


def paragraph(text, style=BODY):
    return Paragraph(text, style)


def frame_table(rows, widths, *, header=True, stamp=True, padding=6):
    formatted = []
    for index, row in enumerate(rows):
        style = CELL_HEADER if header and index == 0 else CELL
        formatted.append([paragraph(str(value), style) for value in row])
    table = Table(formatted, colWidths=widths, hAlign="LEFT", repeatRows=int(header))
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ("ROWBACKGROUNDS", (0, int(header)), (-1, -1), [colors.white, SOFT]),
        ("LINEBELOW", (0, -1), (-1, -1), .6, LINE),
    ]
    if header:
        commands.append(("BACKGROUND", (0, 0), (-1, 0), PURPLE))
    table.setStyle(TableStyle(commands))
    return [table, Spacer(1, 3), *([paragraph(escape(team_stamp()), SMALL)] if stamp else []), Spacer(1, 7)]


class FlowDiagram(Flowable):
    def __init__(self, labels):
        super().__init__()
        self.labels = labels
        self.width, self.height = WIDTH, 74

    def draw(self):
        canvas = self.canv
        gap = 12
        width = (WIDTH - gap * (len(self.labels) - 1)) / len(self.labels)
        for i, (title, subtitle) in enumerate(self.labels):
            x = i * (width + gap)
            canvas.setFillColor(SOFT)
            canvas.roundRect(x, 15, width, 50, 8, fill=1, stroke=0)
            canvas.setFillColor(PURPLE)
            canvas.setFont(BOLD, 12)
            canvas.drawCentredString(x + width / 2, 46, title)
            canvas.setFillColor(SUBTLE)
            canvas.setFont(FONT, 10)
            canvas.drawCentredString(x + width / 2, 29, subtitle)
            if i < len(self.labels) - 1:
                canvas.setStrokeColor(TEAL)
                canvas.line(x + width + 2, 40, x + width + gap - 2, 40)
                canvas.line(x + width + gap - 6, 43, x + width + gap - 2, 40)
                canvas.line(x + width + gap - 6, 37, x + width + gap - 2, 40)


class InterceptDiagram(Flowable):
    """A toy corridor showing the difference between following and cutting off."""

    def __init__(self):
        super().__init__()
        self.width, self.height = WIDTH, 113

    def draw(self):
        canvas = self.canv
        canvas.setFillColor(SOFT)
        canvas.roundRect(0, 7, WIDTH, 100, 8, fill=1, stroke=0)
        points = (75, 161, 247, 333, 419)
        y = 52
        canvas.setStrokeColor(PURPLE)
        canvas.setLineWidth(1.6)
        canvas.setDash(5, 4)
        canvas.line(points[0], y, points[-1], y)
        canvas.setDash()
        for index, x in enumerate(points):
            canvas.setFillColor(PURPLE if index == 0 else colors.white)
            canvas.circle(x, y, 6, stroke=1, fill=1)
        canvas.setFillColor(colors.HexColor("#ad375d"))
        canvas.circle(points[3], 88, 6, stroke=0, fill=1)
        canvas.setStrokeColor(colors.HexColor("#ad375d"))
        canvas.line(points[3], 80, points[3], 62)
        canvas.line(points[3] - 3, 66, points[3], 62)
        canvas.line(points[3] + 3, 66, points[3], 62)
        canvas.setFont(BOLD, 11)
        canvas.drawString(points[3] + 12, 84, "Rival")
        canvas.setFillColor(INK)
        canvas.drawCentredString(points[0], 29, "Robot now")
        canvas.drawCentredString(points[3], 29, "Third upcoming cell")


class GuideDocument(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style is TITLE:
            title = flowable.getPlainText()
            key = f"chapter-{CHAPTERS.index(title)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title, key)


def picture(path, caption, width, max_height):
    image = Image(str(path))
    scale = min(width / image.imageWidth, max_height / image.imageHeight)
    image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
    return [image, Spacer(1, 4), paragraph(caption, SMALL), Spacer(1, 6)]


class Guide:
    def __init__(self):
        self.story = []
        self.chapter_index = 0

    def add(self, *blocks):
        for block in blocks:
            self.story.extend(block if isinstance(block, (list, tuple)) else [block])

    def text(self, *paragraphs):
        self.add(*(paragraph(p) for p in paragraphs))

    def sub(self, title, *paragraphs):
        self.add(paragraph(title, SUB))
        self.text(*paragraphs)

    def table(self, rows, fractions, *, padding=6):
        self.add(frame_table(rows, [WIDTH * f for f in fractions], padding=padding))

    def note(self, title, text):
        card = Table([[paragraph(f"<b>{title}</b><br/>{text}", CELL)]], colWidths=[WIDTH])
        card.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), SOFT),
            ("LINEBEFORE", (0, 0), (0, -1), 3, TEAL),
            ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        self.add(Spacer(1, 3), card, Spacer(1, 9))

    def chapter(self, label, intro):
        title = CHAPTERS[self.chapter_index]
        self.chapter_index += 1
        self.add(PageBreak(), paragraph(label, KICKER), paragraph(title, TITLE), paragraph(intro, LEAD))

    def cover(self):
        self.add(Spacer(1, 16), paragraph("CS-370  /  OPEN ENDED LAB  /  STUDY & VIVA GUIDE", KICKER),
                 paragraph("Autonomous<br/>Delivery Lab", COVER),
                 paragraph("What we built, how it works, what the numbers mean, and what remains.", LEAD))
        self.note("Your project at a glance",
                  "A robot in a 28 × 28 simulated city must deliver five parcels. It plans under fog, "
                  "pays tolls from a budget, protects a fragile parcel, sometimes slips, and tries to avoid "
                  "an interceptor. The route planner, game logic, simulator, experiments, desktop demo, and local "
                  "language-model dispatcher are implemented. Final presentation preparation and instructor-specific "
                  "submission checks remain.")
        self.text("This is a detailed companion for learning and viva practice. The separate eight-page "
                  "report is the shorter technical draft for the assignment.")
        self.add(paragraph("Find the topic you need", SUB))
        pages = list(enumerate(CHAPTERS, start=2))
        half = len(pages) // 2
        def contents_entry(page, title):
            return f'<link href="#chapter-{page - 2}"><b>{page:02}</b> &nbsp; {title}</link>'

        contents = [(contents_entry(*a), contents_entry(*b)) for a, b in zip(pages[:half], pages[half:])]
        self.add(frame_table(contents, [WIDTH / 2] * 2, header=False, stamp=False))

    def finish(self):
        if self.chapter_index != len(CHAPTERS):
            raise ValueError("The contents list and the written guide differ.")
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        document = GuideDocument(str(OUTPUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                                 topMargin=49, bottomMargin=51, title="Autonomous Delivery Lab Study Guide",
                                 author=team_stamp())
        document.build(self.story, onFirstPage=page_furniture, onLaterPages=page_furniture)


def page_furniture(canvas, document):
    canvas.saveState()
    canvas.setFillColor(PURPLE)
    canvas.rect(0, PAGE_HEIGHT - 7, PAGE_WIDTH, 7, stroke=0, fill=1)
    canvas.setFont(BOLD, 9)
    canvas.drawString(MARGIN, PAGE_HEIGHT - 30, "AUTONOMOUS DELIVERY LAB")
    canvas.setFont(FONT, 9)
    canvas.drawRightString(PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 30, "STUDY & VIVA GUIDE")
    canvas.setStrokeColor(LINE)
    canvas.line(MARGIN, 35, PAGE_WIDTH - MARGIN, 35)
    canvas.setFont(FONT, 8.7)
    canvas.setFillColor(SUBTLE)
    canvas.drawString(MARGIN, 22, team_stamp())
    canvas.drawRightString(PAGE_WIDTH - MARGIN, 22, f"{document.page}")
    canvas.restoreState()


def summary(name):
    return json.loads((ROOT / "results/logs" / f"{name}.json").read_text(encoding="utf-8"))


def world_pages(guide):
    guide.chapter("START HERE", "A complete practice run combines a route planner, a local opponent model, and a simulator.")
    guide.text("<b>Autonomous</b> means the software chooses actions on its own once you give it the goal and settings. "
               "A human starts the run and can change parameters. During the run, the robot reads what it can see, "
               "picks a move, and responds when the actual outcome differs from the plan.")
    guide.add(FlowDiagram([("Sense", "Update known cells"), ("Plan", "Search for all stops"),
                           ("Act", "Try one move"), ("Update", "Record the true result")]))
    guide.add(paragraph(escape(team_stamp()), SMALL))
    guide.sub("The three parts that do the work",
              "<b>Route planner.</b> It tries to find a whole route to every undelivered stop. It uses the current "
              "position, delivered parcels, toll balance, health, and the terrain the robot knows.",
              "<b>Tactical decision.</b> A nearby visible interceptor can make the next route move dangerous. "
              "The robot checks a small local game and can choose to move differently or wait.",
              "<b>Simulator.</b> This is the digital world that actually applies each move, draws slips, pays "
              "terrain and toll costs, updates the parcel, moves the rival, and checks how the game ended.")
    guide.sub("How the work developed",
              "We first verified that the city loaded correctly and repaired the unfinished loop that built "
              "the terrain cost map. Next we modelled legal actions, deliveries and resource state. We then "
              "wrote the search algorithms, their heuristic, the rival game, fog and slip handling, and the "
              "seeded experiments. Finally we built the desktop replay, added rival strategies and themed the UI.")
    guide.text("The cost-map fix mattered because the Python loop must fill all cells before it returns. "
               "The NumPy version does the same mapping in bulk, using infinity for blocked cells. "
               "We timed the methods only after confirming their outputs agreed.")
    guide.note("Your simplest viva explanation",
               "The planner proposes a route. The simulator executes one action at a time. The robot senses "
               "what actually changed and replans when necessary. The rival tries to intercept it.")

    guide.chapter("PART A / WORLD", "A grid cell is a square on the map. Its coordinate is (row, column), starting at zero.")
    guide.text("Instance <b>ba0a4959</b> is the team's instructor-generated city. It is stored in "
               "<b>instance.json</b> and <b>grid_ba0a4959.npy</b>. The first file describes the rules and "
               "coordinates. The second stores the actual 28 × 28 terrain array.")
    guide.add(picture(ROOT / "results/figures/city_ba0a4959.png",
                      "The full city for the viewer. The robot's fog-limited map reveals only what it has observed.",
                      350, 275))
    guide.table([("Code", "Terrain", "Entry cost", "Cells"), ("-1", "Blocked", "No entry", 141),
                 (0, "Road", 2, 259), (1, "Grass", 6, 192), (2, "Mud", 7, 126), (3, "Ford (water crossing)", 9, 66)],
                (.13, .39, .27, .21))
    guide.text("The depot is <b>(4, 3)</b>. The five stops are P1 (3, 0), P2 (1, 16), P3 (1, 11), "
               "P4 (9, 9), and P5 (11, 5). The 141 blocked cells make up 17.98% of the 784 cells. "
               "That actual count differs from the generator's obstacle-density parameter of 0.175.")

    guide.chapter("PART A / STATE", "A state is the complete snapshot the planner needs to decide what can happen next.")
    guide.table([("State field", "What it tells us"), ("Position", "Where the robot is, using a (row, column) pair."),
                 ("Delivered stops", "Which parcels are already delivered. A set prevents counting a stop twice."),
                 ("Remaining toll budget", "How much money the robot can still spend to enter toll cells."),
                 ("Fragile health", "How much integrity the fragile parcel has left. Empty when the twist is off.")],
                (.30, .70))
    guide.sub("Why a position alone is insufficient",
              "Two robots could be on the same cell with different futures. If one already delivered P2, it "
              "does not need to revisit it or protect that parcel. If the other has less toll money, it may "
              "need a different road. This is why the search remembers full states and can revisit the "
              "same coordinate with different parcels or resources.")
    guide.sub("Action, transition and successor",
              "An <b>action</b> is an attempt to move up, down, left, or right. With the fragile parcel aboard, "
              "a move can be normal or careful. Waiting is available in tactical play. A <b>transition</b> "
              "applies a legal move to the current state. A <b>successor</b> is the resulting state the "
              "planner can consider. Boundaries, blocked cells and unaffordable tolls reject entry.",
              "<b>Example:</b> entering a grass cell costs 6 movement units. If that cell is also a gate "
              "charging 3, the movement total grows by 6 and the toll budget decreases by 3. Starting "
              "on the depot incurs no entry charge. On a successful arrival, an eligible stop is marked delivered.")
    guide.note("Goal and loss",
               "The route goal is to deliver every parcel. Returning to the depot is unnecessary. In the rival "
               "simulation, all deliveries must finish without capture or parcel breakage.")

    guide.chapter("PART A / TWISTS", "A twist is an extra rule that changes what the robot knows, which moves it can make, or what actions cost.")
    guide.sub("1. Fog means partial observability",
              "The true map is complete. The robot keeps a <b>known map</b> that starts mostly unknown and "
              "remembers cells it has observed. The demo reveals cells within Manhattan distance 2 at the "
              "start and after each turn. That creates a diamond around the robot. For example, two steps north "
              "is visible, while two steps north and one east is outside the radius.",
              "When planning, the robot temporarily treats unknown cells as cheap permitted terrain, usually road. "
              "The route is therefore <b>provisional</b>: a useful guess that may change. The viewer sees the "
              "full map for explanation. The simulator enforces it, and the fog planner receives its observation-based map.")
    guide.sub("2. Toll gates mean a limited entry budget",
              "The demo starts with 12 toll units. Gates at (3, 3) and (5, 3) charge 3 and 2 on entry, respectively. "
              "Each entry is charged, including revisits. If an entry costs more than the remaining balance, it "
              "is unavailable. A toll changes which paths are feasible. The route score optimizes travel plus "
              "careful-movement cost, and keeps toll payments in a separate counter.")
    guide.sub("3. Fragile Parcel adds health and protection",
              "P2 means stop 2 at (1, 16). Its parcel has 3 health in the demo. A normal entry onto mud or ford "
              "while carrying it loses 1 health. A careful entry prevents that damage and adds 3 movement units. "
              "Health must stay above zero, including on the move into P2. A broken parcel ends the episode as "
              "a loss. The parcel cannot take further damage once delivered.",
              "<b>Example:</b> crossing mud normally costs 7 and takes health from 2 to 1. Crossing mud carefully "
              "costs 10 and keeps health at 2. The choice can make a short, rough route more expensive than a longer detour.")
    guide.note("Which values came from where?",
               "Fog and toll gates were assigned. The fog radius, specific fees and fragile-health values are "
               "editable demonstration settings. The handout requires formal instructor approval for the third twist; "
               "the implementation and team-approved demo settings do not establish that record.")

    guide.chapter("PART A / AGENT MODEL", "PEAS is a checklist for describing a task environment in a viva or report.")
    guide.table([("PEAS", "Meaning in this project"),
                 ("Performance", "Deliver every parcel intact, avoid capture, meet toll constraints, and reduce travel cost."),
                 ("Environment", "City grid, depot, stops, terrain, obstacles, fog, toll gates, slips, and interceptor."),
                 ("Actuators", "Four movement directions, normal/careful movement, and a tactical wait."),
                 ("Sensors", "Position and resources, known terrain near the robot, step outcomes, and the rival when visible.")],
                (.27, .73))
    guide.sub("How to classify the environment",
              "<b>Partially observable.</b> Fog hides terrain and sometimes the rival. "
              "<b>Stochastic.</b> The attempted direction can slip, so the same intended move can have different results.",
              "<b>Sequential.</b> Early spending, parcel damage, and route choices affect later moves. "
              "<b>Dynamic.</b> The rival can change position during the episode, even though terrain itself is static.",
              "<b>Discrete.</b> The robot occupies individual grid cells and makes identifiable moves. "
              "<b>Multi-agent.</b> The robot and rival have competing objectives.")
    guide.sub("What kind of agent is this?",
              "The route planner is <b>goal-based</b> because it searches for completion of all deliveries. "
              "It also uses costs to select among routes. The tactical part uses a <b>utility score</b> to "
              "rank intermediate positions by delivery progress, safety, and resources.",
              "A <b>reflex rule</b> such as 'always choose the cheapest neighbouring tile' would miss the larger "
              "problem. It could circle the depot, spend the toll budget too early, or arrive near the rival "
              "with no escape. Our robot looks ahead and keeps memory of both the state and its observations.")


def search_pages(guide):
    guide.chapter("PART B / SEARCH BASICS", "Route search explores possible states before committing to a route. Different algorithms explore them in different orders.")
    guide.text("The <b>frontier</b> contains states discovered but still waiting to be considered. "
               "<b>Expanding</b> a state means listing the possible transitions out of it. "
               "A parent record shows how the planner got there, so the program can trace back from goal to start "
               "and return the actions in the correct order.")
    guide.sub("BFS: breadth-first search",
              "BFS puts discovered states at the back of a queue and processes the oldest first. "
              "It visits all states one move away before states two moves away. With the normal BFS objective "
              "this finds a goal with the fewest moves, but it can choose expensive terrain. It keeps many "
              "states in memory when the search grows wide.")
    guide.sub("UCS: uniform-cost search",
              "UCS prioritizes the lowest total movement cost so far. A longer road route can therefore beat "
              "a shorter mud route. It keeps the cheapest known way to reach a full state and ignores outdated "
              "higher-cost entries. On a fixed problem with nonnegative costs, the first goal removed from "
              "its priority queue gives a cheapest route.")
    guide.sub("DLS: depth-limited search",
              "DLS follows one branch using a stack and refuses to go deeper than a set number of moves. "
              "If a route continues beyond that limit, the result can be a cutoff. A cutoff means the program "
              "stopped exploring because of a limit. It does not establish that the goal is impossible.")
    guide.sub("IDS: iterative deepening search",
              "IDS repeats DLS with limits 0, 1, 2, and so on. It spends extra computation by exploring the "
              "top of the search tree again. It generally keeps less memory because it follows one branch at a time. "
              "A current-path set prevents a state looping back to an ancestor. The set removes a state when "
              "backtracking so other branches can still use it.")
    guide.note("Two quick viva comparisons",
               "BFS cares about the number of moves. UCS cares about total movement cost. "
               "DLS tries one depth limit, while IDS repeats the search at increasing limits.")

    guide.chapter("PART B / INFORMED SEARCH", "A heuristic is a guess about what remains. It lets a planner decide which state is worth exploring next.")
    guide.table([("Symbol", "Plain meaning"), ("g", "Movement cost already paid on this candidate route."),
                 ("h", "Estimated movement cost still needed to finish the remaining deliveries."),
                 ("f", "Priority used to decide what A* considers next.")], (.20, .80))
    guide.sub("Greedy best-first search",
              "Greedy picks the smallest h. It can be quick when the estimate gives a good sense of direction. "
              "It can also pick a route that seems close to finishing even after spending more than an alternative.")
    guide.sub("A* search",
              "A* picks states by <b>f = g + h</b>. It considers both what the route already spent and what it "
              "might still cost. This project can update a state if a cheaper route reaches it. Under the "
              "standard conditions, including an admissible heuristic on a fixed problem and no binding resource "
              "limit on the search, A* can return an optimal route for the movement-cost objective.")
    guide.sub("Weighted A*",
              "Weighted A* uses <b>f = g + w × h</b> with w greater than 1. A larger multiplier pushes the search "
              "toward what looks close to the goal. It can expand fewer states and can return a more expensive route. "
              "That choice trades some certainty about cost for search speed.")
    guide.note("Practice calculation",
               "Candidate X has g = 8 and h = 10. Candidate Y has g = 13 and h = 2. "
               "UCS considers X first (8 &lt; 13). Greedy considers Y first (2 &lt; 10). "
               "A* also considers Y first because 13 + 2 = 15, which is below 8 + 10 = 18.")
    guide.text("The task is a <b>single multi-stop route problem</b>. The search can choose which parcel is "
               "delivered next. Solving five unrelated start-to-stop routes would lose the actual position, "
               "resource use and delivery history carried from one stop to the next.")

    guide.chapter("PART B / THE HEURISTIC", "The custom estimate looks at every undelivered parcel and adds a minimum possible protection charge.")
    guide.sub("First estimate the remaining terrain cost",
              "Make an easier version of the planning map. Keep permitted cells and their terrain costs, but "
              "temporarily lower entry cost at delivery cells to the cheapest terrain cost. Ignore toll constraints "
              "and fragile damage for this estimate. Reverse Dijkstra, a shortest-path search run backward from each stop, "
              "computes the cheapest relaxed cost from other cells to that stop.",
              "The code tries the possible orders of remaining stops through a <b>subset recurrence</b>. It reuses "
              "an answer for the same remaining set and location at a stop. Take the cheapest relaxed order. "
              "Then add back one terrain premium per remaining stop: the stop's real entry cost minus the cheapest "
              "entry cost. Any actual delivery route must enter that cell and pay at least the premium once.")
    guide.sub("Then add protection that cannot be avoided",
              "A reverse 0-1 search computes the minimum number of rough entries needed to reach P2, ignoring "
              "situations that can only make the real route harder. A rough entry counts as 1 and ordinary terrain "
              "as 0 in that calculation. If health is H and normal damage is D, at most floor((H − 1) / D) "
              "rough entries can be unprotected. Every extra required rough entry needs a careful move.",
              "<b>Example:</b> suppose even an optimistic route to P2 needs three rough entries, and the parcel "
              "has 2 health with damage 1. One rough entry can be normal. At least two must be careful. "
              "The protection lower bound is 2 × 3 = 6 extra movement units.")
    guide.sub("Admissible and consistent in easy words",
              "<b>Admissible</b> means h never overestimates the cheapest remaining cost in that planning problem. "
              "We relaxed constraints, counted required stop premiums once, and counted unavoidable protection "
              "separately. <b>Consistent</b> means the estimate cannot drop by more than a legal move costs: "
              "<b>h(current) ≤ move cost + h(next)</b>. A careful rough move that reduces required protection "
              "has paid its surcharge. The check passed on 14,212 sampled transitions in the fixed world.")
    guide.note("Fog changes the problem", "A lower bound on an optimistic map applies to that map. Discovering "
               "an obstacle changes the map and can make the new route longer.")

    guide.chapter("PART B / SEARCH EVIDENCE", "The full-city result, small-crop averages and time limits answer different questions.")
    guide.table([("Planner or estimate", "28 × 28 outcome", "Expanded", "Cost"),
                 ("Custom A*", "47-move solution", "237", "198"),
                 ("A* without protection bound", "47-move solution", "306", "198"),
                 ("Greedy with custom h", "47-move solution", "47", "226"),
                 ("Weighted A* with custom h", "47-move solution", "47", "198"),
                 ("BFS / UCS / DLS / IDS", "Reached expansion cap", "12,000 each", "-")],
                (.36, .32, .18, .14))
    guide.text("These are fixed-map planning runs with the resource rules, before random execution or rival "
               "moves. The capped searches are unresolved in this budget. No full-city UCS solution was "
               "measured within that limit. UCS did confirm A* costs on the smaller crops.")
    guide.sub("Why we also used 30 connected city crops",
              "A 5 × 5 crop is a small piece of the real city. Each seeded crop task chooses a depot, three "
              "stops and a gate. Keeping the same crops across methods makes the comparison easier. A* with "
              "nearest Manhattan averaged 183.4 expansions, farthest Manhattan 150.4, a minimum spanning tree "
              "116.8, and the custom estimate 11.7. Manhattan counts row and column steps. A spanning tree "
              "connects the stops with a low-cost set of links, without specifying a full delivery tour.",
              "An <b>ablation</b> removes one part to see what it contributes. Removing protection from the estimate "
              "kept cost 198 on the full city and raised expansions from 237 to 306. Across 30 crops the mean "
              "saving was 0.9 expansions, with an interval spanning zero. That benefit varies by scenario.")
    guide.sub("A genuine trade-off and a memory lesson",
              "On crop 7, weighted A* expanded 11 nodes and cost 47. Standard A* expanded 16 and cost 40. "
              "The cost penalty was (47 − 40) / 40 = <b>17.5%</b>. Under the shared 32 KiB traced-memory cap, "
              "IDS solved 5 of 30 and A* solved 29. IDS hit the expansion limit on its other 25 cases. One A* "
              "case hit the memory limit. The memory metric is incremental traced Python allocation, not total RAM.")


def rival_pages(guide):
    guide.chapter("PART C / OPPONENT", "The interceptor is the rival in the simulated city. Its job is to reach a place the robot is likely to pass.")
    guide.sub("Think of an opponent cutting you off at a junction",
              "A pursuer might always aim for the robot's current cell. An <b>interceptor</b> aims ahead. "
              "In this project the real rival takes a waypoint from the robot's provisional route, normally the "
              "third upcoming cell. If the route is shorter it uses the last available waypoint.",
              "The rival uses BFS on the simulator's true map to find a traversable move toward that waypoint. "
              "If the exact waypoint cannot be reached, it uses a closest reachable option. The demo spawns "
              "the rival using a seed, normally at least 10 Manhattan cells from the depot when possible. "
              "The robot moves first, and the rival moves every second robot turn in the benchmark.")
    guide.add(InterceptDiagram(), paragraph("Illustration of the waypoint rule on a toy corridor.<br/>"
                                           + escape(team_stamp()), SMALL))
    guide.sub("Capture and the end of the run",
              "Capture occurs when the two end up on the same cell. The robot can enter the rival's cell "
              "during an intended move or a slip. The rival can also arrive at the robot's cell on its reply. "
              "A rival reply is skipped after the robot finishes intact or breaks the parcel. The simulator "
              "checks capture on the robot's move, so arriving on a rival-occupied final stop still loses.")
    guide.sub("The real rival and the robot's opponent model",
              "The real opponent follows the waypoint code described above. When the rival is visible, the "
              "robot considers a <b>reduced game</b> in a local window around itself. A radius of 3 means up "
              "to 7 × 7 cells, clipped by the map edge. It considers possible legal moves and waits, using "
              "the known or assumed terrain. It cannot see every part of the true map. The deterministic local "
              "game looks ahead three individual player actions, called <b>plies</b>, by default.")
    guide.note("What came from the instructor?",
               "The instance assigns the interceptor role, depth 3, and 22% slip probability. "
               "Waypoint selection, spawn rules, move interval and capture conventions are documented demo choices. "
               "An earlier equal-speed pilot produced 30 deterministic draws. The current comparison keeps interval 2 fixed.")

    guide.chapter("PART C / GAME SEARCH", "Minimax and Alpha-Beta help the robot choose an action when another agent can respond.")
    guide.sub("Minimax in three sentences",
              "The robot is <b>MAX</b> because it wants a high score. The rival is <b>MIN</b> because the "
              "model assumes it prefers a low robot score. At limited depth, the program scores leaf states "
              "and works back up: maximize at robot turns and minimize at rival turns.")
    guide.note("A small game tree you can explain aloud",
               "Robot action A can be answered with scores 5 or 2, so MIN gives A a value of 2. "
               "Action B can be answered with scores 1 or 8, so MIN gives B a value of 1. MAX selects A. "
               "Alpha-Beta can skip B's second reply after seeing 1 because A already guarantees 2, "
               "and more replies can only lower B's minimum.")
    guide.sub("Alpha-Beta and move ordering",
              "Alpha is the best lower bound MAX can safeguard. Beta is the best upper bound MIN can force. "
              "When the bounds meet, additional branches cannot improve the decision. This skip is called "
              "<b>pruning</b>. Ordering promising moves early helps discover useful bounds sooner. Alpha-Beta "
              "preserves the Minimax score for the same tree. Equally good moves can tie.")
    guide.table([("Feature", "Selected weight", "What makes it useful"),
                 ("Deliveries", "+125", "Strongly rewards progress on the task."),
                 ("Progress distance", "−1.5", "Penalizes distance and repeated visits."),
                 ("Intercept margin", "+2", "Prefers a better position relative to the waypoint."),
                 ("Mobility", "+4", "Values having legal escape options."),
                 ("Budget and health", "+0.5 / +1.6", "Rewards preserving toll money and parcel integrity."),
                 ("Movement cost", "−0.3125", "Penalizes local cost spent along the branch.")],
                (.29, .22, .49))
    guide.text("These seven features score unfinished states. Terminal outcomes use larger positive or negative "
               "scores for success or failure. Eight weight profiles were tried on 30 crops each; "
               "profile 7 was selected using wins, loss count, deliveries and cost.")
    guide.text("The margin compares the rival's distance to the waypoint with the robot's distance. Budget and "
               "health are measured relative to their starting values. Mobility counts available neighbouring cells.")

    guide.chapter("PART C / EXECUTION", "A slip is a random redirection of an attempted move. Replanning means calculating a new route from the updated state.")
    guide.sub("What 22% means for one move",
              "Suppose the robot tells itself to go RIGHT. It tries RIGHT with probability 78%. "
              "With probability 22% it tries UP, DOWN, or LEFT, chosen uniformly. Each alternate direction "
              "has about a 7.33% chance. A blocked redirect leaves the robot on its old cell. "
              "Waiting does not draw a slip. Over 100 attempted moves you expect about 22 slips on average; "
              "the exact number varies and a turn that waits is not an attempted move.")
    guide.sub("A turn, in the order things happen",
              "<b>1. Decide.</b> Read the route and visible opponent. If appropriate, run local game search, "
              "check possible redirects, or request a safer detour. <b>2. Attempt.</b> The simulator samples "
              "whether the move slips, keeps the normal/careful mode, and applies the chosen direction if legal.",
              "<b>3. Apply consequences.</b> Update position, movement cost, toll money, health and delivery status. "
              "Check contact with the rival. Let the rival respond if it is due and the episode remains active. "
              "<b>4. Observe and replan.</b> Reveal nearby terrain, record the event, and replan after every slip. "
              "A route affected by new terrain or a changed tactical action can also trigger a replan.")
    guide.sub("How the project handles uncertainty",
              "Minimax and Alpha-Beta use deterministic moves, as the assignment requests. The simulator "
              "allows an attempted move to turn out differently. The slip-aware decision layer separately "
              "scores each possible redirect when the rival is visible. It predicts the opponent's reply on the "
              "belief map. A prediction can be wrong because the simulator sees hidden terrain.",
              "If a single rough entry could destroy the fragile parcel and the robot sees that risk on an "
              "alternate slip direction, it can use careful mode before attempting the move. That costs 3 more "
              "on a successful entry, but protects the parcel if the move redirects.")
    guide.note("Why blocked slips still cause a replan",
               "The robot did not arrive where the route expected. Even when it stays still, the remaining "
               "route has to be checked from the actual position.")


def results_pages(guide):
    guide.chapter("EXPERIMENTS / RIVAL POLICIES", "A policy is the rule the robot uses to choose what to do in a state. We compared five policies under the same simulator rules.")
    guide.sub("What changed between the policies",
              "<b>One-turn forecast.</b> Score likely results of an attempted move and a predicted rival reply. "
              "<b>Two-turn forecast.</b> Also look at which follow-up action would be possible after each first outcome.",
              "<b>Proactive detours.</b> If the next few planned cells go too close to the visible rival, "
              "ask A* for a route that penalizes that exposure. Accept it only if the next four steps are "
              "less exposed. This penalty guides the planner and does not add to measured travel cost.",
              "<b>Detour when stalled.</b> Use the two-turn forecast, but try a detour only when the last "
              "six recorded positions cover three or fewer distinct cells and the other eligibility rules hold. "
              "The strategy addresses repeated waiting or circling without constantly changing the route.")
    overview = summary("policy_overview")
    labels = {"one_turn": "One-turn forecast", "two_turn": "Two-turn forecast",
              "detour": "One turn + proactive detours", "combined": "Two turns + proactive detours",
              "escape": "Detour when stalled"}
    rows = [("Policy", "Win", "Draw", "Loss")]
    for name in ("escape", "two_turn", "one_turn", "detour", "combined"):
        rates = overview["outcomes"][name]["rates"]
        rows.append((labels[name], *(rates[status]["count"] for status in ("win", "draw", "loss"))))
    guide.table(rows, (.55, .15, .15, .15))
    guide.text("<b>Read the numbers:</b> each row has 60 episodes at 22% slip. Detour-when-stalled won most "
               "(18). Two-turn forecasting lost least (29). The one-turn policy won 16 on these same scenarios. "
               "The +3.3 percentage point paired win difference for detour-when-stalled had a 95% interval of "
               "about −9.2 to +15.9 points, so the samples do not establish a reliable win advantage.")
    guide.note("Why the dashboard selects it", "The dashboard ranks saved policies by wins, breaking ties "
               "by fewer losses. This is a choice for the recorded benchmark and demo, rather than a performance guarantee.")

    guide.chapter("EXPERIMENTS / PROVENANCE", "The numbers came from the Python simulator on your instructor-provided city and seeded variants.")
    guide.sub("What a seed does",
              "A <b>seed</b> is a number that starts a repeatable random sequence. The full-city experiment "
              "derives scenario seeds from the sorted CMS IDs plus an index and an offset. It keeps the "
              "same map and five stops, but picks a reachable start, toll budget and parcel health. A "
              "separate random stream picks the rival's spawn. Paired policies share the same starting settings, "
              "even though different moves and waits can change when random slip draws occur.")
    guide.table([("Result", "What was run"),
                 ("13 wins / 4 draws / 13 losses", "Original 30 full-city variants at 22% slip with the one-turn policy, used in the technical report."),
                 ("18 wins / 10 draws / 32 losses", "Detour-when-stalled on 60 different full-city variants. Five policies shared those 60 seeds: 300 episodes in total."),
                 ("Seed 8: one win", "One verified demonstration using the original depot and stops. This is the replay shown in the UI."),
                 ("Cost 198 / 237 expansions", "A* route search on the fixed full city with known terrain and no execution slips or rival moves.")],
                (.38, .62))
    guide.sub("Other measurements and how to read them",
              "In the original one-turn study, 0%, 22%, and 50% slip produced 21, 13, and 0 wins out of 30. "
              "At 22% the mean was 18.9 slips and 18.9 slip replans per episode. In the 11 pairs where both "
              "0% and 22% runs won, the mean extra cost was 229.2 units. Across all runs, a loss that ends "
              "early can appear cheap. Completion costs should be compared among completed runs.",
              "At depth 3 with ordering, mean visited nodes were 108.9 for Minimax and 50.1 for Alpha-Beta. "
              "Mean per-case pruning was 32.3%; dividing the two overall means gives a different statistic. "
              "The NumPy cost map agreed at all 784 cells and ran 12.67× faster in the recorded benchmark.")
    guide.note("Confidence intervals", "These describe how uncertain an estimate is across sampled scenarios. "
               "The project uses Wilson intervals for proportions and Student t intervals for means. "
               "A measured difference on one batch can shrink or reverse on another.")

    guide.chapter("PART E / DESKTOP DEMO", "The Tkinter dashboard runs the simulator locally and plays back the recorded position history.")
    guide.add(picture(ROOT / "output/delivery_dashboard.png",
                      "Actual seed 8 dashboard. The replay is stopped partway through, while Current Run shows the final outcome.",
                      WIDTH, 280))
    guide.table([("Area", "What you are looking at"),
                 ("Planner and heuristic", "Choose a search algorithm and, where applicable, its estimate. Route-detour modes use A*."),
                 ("World parameters", "Change slip probability, seed, rival interval, or a stop using ID,row,column."),
                 ("Twists and rival strategy", "Switch fog, tolls, Fragile Parcel or the interceptor on/off. Compare the available policies."),
                 ("Map and playback", "Dashed purple is the initial plan. Cyan is the route actually taken so far. The robot is purple, the rival is pink, and delivered stops turn green."),
                 ("Counters beneath the map", "Travel cost, toll balance, and slip replan count follow the selected step. Plan Nodes counts expansions for the initial plan."),
                 ("Saved Rival Games / Current Run", "Saved results are benchmark counts. Current Run summarizes this particular live simulation. Saved Tree Search reports depth-3 Minimax and Alpha-Beta averages.")],
                (.34, .66))
    guide.text("The team names and CMS IDs are in the footer. The dark panels, blue corner lighting and "
               "purple button glow are visual styling.")

    guide.chapter("WORKED EXAMPLE / SEED 8", "This example was rerun on the original depot and stops with A*, the custom heuristic, 22% slip, and detour-when-stalled.")
    _, _, plan, run = run_demo(seed=8, tactical_horizon=2, threat_detours="stalled")
    trace = run["trace"]
    assert run["status"] == "win" and run["slips"] == run["replans_caused_by_slip"]
    guide.text(f"Before moving, the robot's optimistic plan predicted <b>{plan.solution_depth} moves</b> "
               f"and <b>{plan.total_cost:g} movement units</b>, expanding {plan.nodes_expanded} states. "
               f"The robot started with 12 toll units and 3 fragile health. The rival spawned at {run['initial_rival_position']}.")
    early = [("Turn", "Intended / actual", "Position", "What changed")]
    for entry, note in zip(trace[:3], ("Entered a gate: +6 movement, −3 toll units.",
                                       "Entered road: +2 movement. Rival took its first move.",
                                       "Slipped into mud: +7 cost, health 3 → 2. Replanned.")):
        early.append((entry["step"], f"{entry['intended']['direction'].value} / {entry['actual']['direction'].value}",
                      entry["state"]["position"], note))
    guide.table(early, (.10, .24, .18, .48))
    guide.sub("See the steps where deliveries changed",
              "The delivery set changes only when the robot arrives at a stop with valid conditions. "
              "The set grows once per parcel as shown below.")
    deliveries = [("Turn", "Completed", "Location", "Delivered set after the turn")]
    prior = set()
    for entry in trace:
        completed = set(entry["state"]["delivered_stops"])
        if completed != prior:
            deliveries.append((entry["step"], ", ".join(f"P{i}" for i in sorted(completed - prior)),
                               entry["state"]["position"], ", ".join(f"P{i}" for i in sorted(completed))))
            prior = completed
    guide.table(deliveries, (.14, .20, .22, .44))
    guide.text(f"The actual result was a <b>win at turn {run['steps']}</b>. It spent {run['movement_cost']:g} movement "
               f"units and {run['toll_used']} toll units, leaving {run['final_state']['remaining_budget']} toll units. "
               f"There were {run['slips']} slips, {run['replans_caused_by_slip']} slip replans, "
               f"{run['replans_caused_by_discovery']} discovery replans, {run['replans_caused_by_tactics']} "
               f"tactical replans, and {run['threat_detours']} accepted detours.")
    guide.note("Why 84 is different from the final cost", "84 was a provisional route estimate with much of the "
               "map still unknown. The final cost includes real terrain, detours, and slipped moves. This is one "
               "chosen demo seed and finished close to the 180-turn cap.")


def remaining_pages(guide):
    evaluation_path = ROOT / "results/experiments/llm_project_evaluation.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8")) if evaluation_path.is_file() else {}
    summary = evaluation.get("summary", {})
    cases = evaluation.get("cases", [])
    count = summary.get("completed_cases", 0)
    passed = summary.get("passed_cases", 0)
    pct = lambda key: f"{summary.get(key, 0):.0%}"
    mean_time = (sum(case.get("response_time_seconds", 0) for case in cases) / count) if count else 0

    guide.chapter("PART D / LANGUAGE DISPATCHER", "A local language model turns one request into a validated call to one of the project's four AI tools.")
    guide.text("The desktop dashboard's <b>Ask Delivery AI</b> action opens a chat panel. A local Qwen 3 4B model "
               "first identifies the intended project function, then extracts structured arguments. Python validates "
               "the arguments, invokes the selected tool, and formats a response from the tool's actual output. "
               "This design keeps route search, simulation, scheduling and risk inference in the project's tested code.")
    guide.table([("Project tool", "What it does"),
                 ("plan_route", "Runs a selected city route search and returns its route result."),
                 ("simulate", "Runs a seeded delivery episode and reports the actual outcome and resources."),
                 ("reschedule", "Builds the configured city scheduling problem and runs backtracking or min-conflicts."),
                 ("query_risk", "Queries the simulator-trained Bayesian network for a probability with stated evidence.")],
                (.27, .73))
    guide.sub("How a request travels through the system",
              "For a request such as 'find a route with weighted A-star', the model selects <b>plan_route</b> and "
              "extracts the algorithm and weight. Python checks allowed values and types, executes route search, "
              "and presents the measured result. Each request currently invokes one project tool; a sentence that "
              "requires a chain of actions must be asked as separate requests. Invalid arguments or unavailable "
              "model responses are handled as errors rather than being passed directly to Python tools.")
    guide.sub("What the live evaluation measured",
              f"The saved evaluation uses {count} designed natural-language prompts across route planning, simulation, "
              f"rescheduling and risk queries. {passed} of {count} passed all four checks: correct tool, expected "
              f"arguments, successful tool execution, and internally consistent result handling. Tool selection was "
              f"{pct('tool_selection_accuracy')}; argument accuracy was {pct('argument_accuracy')}; execution rate "
              f"was {pct('tool_execution_rate')}; result consistency was {pct('result_consistency_rate')}. Mean "
              f"end-to-end response time in this run was {mean_time:.2f} seconds. These cases are a compact "
              "project-specific functional benchmark, not a measure of general-purpose language reliability.")
    traces = []
    for wanted in (1, 6):
        row = next((case for case in cases if case.get("id") == wanted), None)
        if row:
            actual = row.get("tool_log", [{}])[0] if row.get("tool_log") else {}
            tool = actual.get("tool", "no tool")
            args = escape(json.dumps(actual.get("arguments", {}), sort_keys=True))
            result = actual.get("result", {})
            outcome = result.get("result", result)
            if tool == "plan_route":
                outcome = {key: outcome.get(key) for key in
                           ("status", "algorithm", "total_cost", "nodes_expanded")
                           if key in outcome}
            elif tool == "query_risk":
                outcome = {key: outcome.get(key) for key in
                           ("success", "variable", "evidence", "probability", "percentage")
                           if key in outcome}
            outcome_text = escape(json.dumps(outcome, sort_keys=True, default=str))
            traces.append((f"Case {wanted}: {escape(row.get('prompt', ''))}",
                           f"Tool: <b>{escape(str(tool))}</b>; arguments: <font name='Courier'>{args}</font><br/>"
                           f"Observed result: <font name='Courier'>{outcome_text}</font><br/>"
                           f"Evaluation passed: <b>{row.get('passed', False)}</b>"))
    if traces:
        guide.table([("Recorded trace", "Tool call and observed result"), *traces], (.37, .63), padding=4)
    guide.note("How to read this score", "The benchmark checks known prompts and expected fields. It does not test every phrasing, "
               "unsupported request, language, or adversarial prompt. Model speed depends on the local machine and runtime.")

    guide.chapter("PART E / SUBMISSION READINESS", "The project components are integrated; finish the course-specific approval, rehearsal and submission checks.")
    guide.table([("Ready in the workspace", "Final checks before submission"),
                 ("Parts A-E implementation, including four LLM tools and UI entry point", "Confirm instructor approval for the fragile-parcel twist and document any requested changes."),
                 ("Seeded 20-case LLM evaluation and saved per-case records", "Rehearse the natural-language panel on the presentation machine; allow time for local model startup."),
                 ("Technical report and study guide updated with measured dispatcher results", "Check the assignment's required report template, length, team details and submission files."),
                 ("Regression suite and reproducible project outputs", "Review the final git status, include the intended evidence files, and avoid submitting temporary caches."),
                 ("Viva notes and sample run", "Practise one parameter change, one risk query and one failed or cutoff outcome; explain what each result means.")],
                (.43, .57), padding=3)
    guide.sub("Why the study guide and technical report differ",
              "This guide explains terminology and provides viva walkthroughs. The shorter technical report summarizes "
              "measured algorithms, cohort-specific results, the integrated language dispatcher, and its compact "
              "functional evaluation. The one-turn rival table and newer five-policy dashboard use different "
              "benchmark cohorts; keep those labels and raw run records with their respective results.")
    guide.sub("Ethics and safeguards to discuss",
              "A real delivery failure can affect recipients, dispatchers and people near the vehicle. An automated "
              "dispatcher could invent a stop, ignore a condition, or ask the robot to overspend. Useful safeguards "
              "include argument validation, explicit budget checks, safe handling of an impossible plan, and clear outcome "
              "logs. The project is a classroom simulation, so its win rate does not establish real-world safety.")
    guide.note("Live assessment", "The handout can ask you to change the slip probability, a stop location, or a twist flag "
               "and rerun within about five minutes. Practise describing what changed, why the path changed, "
               "and which saved comparisons use different settings.")

    guide.chapter("VIVA / QUICK REFERENCE", "Use these short definitions first. Then give one example from your actual city.")
    guide.table([("Term", "Easy meaning"),
                 ("Instance / depot / stop", "A particular generated task / the robot's start / a parcel's destination."),
                 ("Terrain / obstacle / ford", "The surface in a cell / a cell that cannot be entered / a water crossing."),
                 ("State / successor", "A snapshot of position, deliveries and resources / the snapshot reached by a legal move."),
                 ("Path / route / replay", "A sequence of cells / the proposed delivery plan / playback of what actually happened."),
                 ("Frontier / expansion", "States waiting to be explored / checking the next legal states from one state."),
                 ("Heuristic / weight", "An estimate of remaining cost / a multiplier controlling how much a feature matters."),
                 ("Admissible / consistent", "Never overestimates / estimate cannot drop by more than one move costs."),
                 ("Rival / interceptor", "The opposing agent / an opponent that heads toward a future route cell."),
                 ("Ply / pruning", "One player's action / safely skipping branches that cannot improve the decision."),
                 ("Slip / replan", "A redirected movement attempt / calculating a route from the new state."),
                 ("Seed / episode / paired", "Starts a repeatable random stream / one complete run / methods share scenario starting conditions."),
                 ("Ablation / baseline", "Remove one component to see its effect / reference method used for comparison.")],
                (.37, .63), padding=3)
    guide.sub("Questions you should be able to answer aloud",
              "<b>Why did the robot pay 6 but lose 3 budget units?</b> The grass cost and toll are separate. "
              "<b>Why does a stop get marked only once?</b> The state stores a set of delivered IDs.",
              "<b>What happens if slip is 0.5?</b> About half of attempted moves are redirected on average. "
              "Risk and replans usually rise. Check measured results rather than assuming a particular run will fail.",
              "<b>What did the latest policy actually improve?</b> It won 18 of 60 against 16 for one turn on the same "
              "scenarios. That is a small measured improvement with uncertainty. Two turns alone had fewer losses.")

    guide.chapter("VIVA / RUN AND VERIFY", "Run these from PowerShell in the AutonomousDeliveryOEL project folder.")
    commands = [
        (r".\.venv\Scripts\python.exe -m src.ui", "Open the desktop dashboard. Click Plan and run route, then scrub the replay."),
        (r".\.venv\Scripts\python.exe -m src.demo --seed 8 --slip 0.22 --rival-policy escape",
         "Repeat the fully worked game from this guide. The CLI saves a replay log."),
        (r".\.venv\Scripts\python.exe -m src.demo --slip 0.5 --stop 2 1 15",
         "Change the probability and move P2 to (1, 15) for a single run."),
        (r".\.venv\Scripts\python.exe -m pytest -q", "Run the regression suite. This verified checkout has 128 passing tests."),
        (r".\.venv\Scripts\python.exe run_all.py", "Recreate the baseline experiments and technical draft."),
        (r".\.venv\Scripts\python.exe run_all.py --reuse-results", "Build the technical draft and its figures from existing measurements."),
    ]
    for command, explanation in commands:
        guide.add(paragraph(escape(command), MONO))
        guide.add(paragraph(explanation, SMALL), Spacer(1, 5))
    guide.sub("Where to check the evidence")
    guide.table([("Look here", "What it supports"),
                 ("CS-370 OEL handout, pp. 2-4", "Assigned Parts A-E, third-twist approval rule, submission format and viva."),
                 ("instance.json and config/demo_rules.json", "Instance facts and separate editable demo settings."),
                 ("src/delivery.py, search.py, heuristics.py", "State transitions, route algorithms and the lower bound."),
                 ("src/rival.py, game_search.py, simulator.py", "Interceptor movement, local game search, slips and turn sequence."),
                 ("results/logs/search_summary.json and game_summary.json", "Recorded route, heuristic, pruning and original rival experiments."),
                 ("results/logs/policy_overview.json and results/tables/", "Newer paired 60-scenario evidence and per-run records."),
                 ("docs/results_guide.md and docs/viva.md", "Reproducible policy comparisons and live demo instructions.")],
                (.48, .52))
    guide.text("Primary assignment source: <i>CS-370 AI - Open Ended Lab (OEL) Autonomous Delivery Agent, Fall 2026</i>. "
               "The master instructions and project assumptions provide proposed implementation settings. "
               "Tested evidence comes from the workspace code and saved experiment outputs.")


def main():
    guide = Guide()
    guide.cover()
    world_pages(guide)
    search_pages(guide)
    rival_pages(guide)
    results_pages(guide)
    remaining_pages(guide)
    guide.finish()
    print(team_stamp())
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
