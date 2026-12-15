"""Autonomous Delivery Lab desktop dashboard and simulation replay."""
import json
import csv
from math import exp
import queue
from threading import Event, Thread
import tkinter as tk
from tkinter import font as tkfont, ttk

from PIL import Image, ImageDraw, ImageFilter, ImageTk

from src.artifacts import RESULTS
from src.branding import team_stamp
from src.config import load_rules, make_problem
from src.demo import prepare_demo_plan, run_demo
from src.heuristics import distance
from src.search import HEURISTIC_ALGORITHMS, plan_route
from src.slip_tactics import POLICIES

BG = "#100922"
PANEL = "#201633"
PLANNER_PANEL = "#281d40"
BOARD = "#100b21"
BORDER = "#40305c"
INK = "#ede6ff"
MUTED = "#c0b0db"
PURPLE = "#955af0"
ROUTE = "#d3a2ff"
TRAIL = "#69e6fb"
RIVAL = "#ff7899"
GREEN = "#59dfad"
ACTIVE_BORDER = "#c18cff"
MAP_BG = "#1b1430"
MAP_RULER = "#302449"
MAP_GRID = "#9280ae"
MAP_HATCH = "#ad9bc6"
TERRAIN = (("Blocked", "#332943"), ("Road", "#504771"), ("Grass", "#2d6251"),
           ("Mud", "#784967"), ("Ford", "#345c83"))
ALGORITHMS_UI = {"bfs": "BFS", "ucs": "UCS", "ids": "IDS", "greedy": "Greedy",
                 "astar": "A*", "dls": "DLS", "weighted_astar": "Weighted A*"}
HEURISTIC_LABELS = {"custom": "Custom", "manhattan": "Manhattan", "farthest": "Farthest stop",
                    "mst": "MST", "zero": "Zero"}
POLICY_LABELS = {"one_turn": "One-turn forecast", "two_turn": "Two-turn forecast",
                 "detour": "One turn + detours", "combined": "Two turns + detours",
                 "escape": "Detour when stalled"}
FONT = "Segoe UI"
MONO = "Consolas"


def read_results(name):
    try:
        return json.loads((RESULTS / "logs" / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def panel(parent, *, bg=PANEL, **options):
    return tk.Frame(parent, bg=bg, highlightbackground=BORDER, highlightthickness=1, **options)


def label(parent, text="", *, size=9, color=INK, bold=False, mono=False, bg=PANEL, **options):
    return tk.Label(parent, text=text, bg=bg, fg=color, borderwidth=0,
                    font=(MONO if mono else FONT, size, "bold" if bold else "normal"), **options)


def draw_map_glow(size, planned, travelled, agent, rival, cell):
    """Render soft halos underneath the crisp route lines and markers."""
    overlay = Image.new("RGBA", size)
    blur = max(2.5, cell * 0.28)
    for points, marker, color, intensity in (
        (planned, agent, "#b77bff", 230),
        (travelled, None, "#4cdcff", 210),
        ((), rival, "#ff6b9a", 185),
    ):
        if len(points) < 2 and marker is None:
            continue
        mask = Image.new("L", size)
        draw = ImageDraw.Draw(mask)
        if len(points) >= 2:
            draw.line(points, fill=intensity, width=max(3, round(cell * 0.44)), joint="curve")
        if marker is not None:
            x, y = marker
            radius = cell * 0.60
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=intensity)
        color_layer = Image.new("RGBA", size, color)
        color_layer.putalpha(mask.filter(ImageFilter.GaussianBlur(blur)))
        overlay.alpha_composite(color_layer)
    return overlay


def panel_light(size, *, span=(0.58, 0.49), center=(1.02, 1.13), strength=0.85,
                color="#334c9b", base=PANEL):
    """Fade colored light across a dark surface."""
    width, height = size
    cols, rows = min(width, 160), min(height, 60)
    rx, ry = span
    cx, cy = center
    mask = Image.new("L", (cols, rows))
    mask.putdata([round(255 * strength * exp(
        -((col / max(1, cols - 1) - cx) / rx) ** 2
        -((row / max(1, rows - 1) - cy) / ry) ** 2))
        for row in range(rows) for col in range(cols)])
    return Image.composite(Image.new("RGB", size, color), Image.new("RGB", size, base),
                           mask.resize(size, Image.Resampling.BILINEAR))


def action_light(size):
    """A purple bloom whose brightest area follows the primary button."""
    width, height = size
    mask = Image.new("L", size)
    inset_x, inset_y = min(14, width // 4), min(10, height // 4)
    ImageDraw.Draw(mask).rounded_rectangle((inset_x, inset_y, width - inset_x, height - inset_y),
                                           radius=8, fill=185)
    return Image.composite(Image.new("RGB", size, "#b67dfd"), Image.new("RGB", size, PLANNER_PANEL),
                           mask.filter(ImageFilter.GaussianBlur(10)))


def light_surface(canvas, painter, layout=None):
    """Repaint a canvas background when the panel is resized."""
    backdrop = canvas.create_image(0, 0, anchor="nw")

    def configure(event):
        if min(event.width, event.height) <= 2:
            return
        canvas.light_image = ImageTk.PhotoImage(painter((event.width, event.height)), master=canvas)
        canvas.itemconfigure(backdrop, image=canvas.light_image)
        if layout is not None:
            layout(event.width, event.height)

    canvas.bind("<Configure>", configure)


class DeliveryUI:
    def __init__(self, root):
        self.root = root
        rules = load_rules()
        self.problem = make_problem(rules=rules)
        self.plan = self.episode = None
        self.messages = queue.Queue()
        self.frame_index = tk.IntVar(value=0)
        self.replay_job = None
        self.busy = False
        self.algorithm = tk.StringVar(value="astar")
        self.heuristic = tk.StringVar(value="custom")
        self.slip = tk.StringVar(value=str(rules["slip"]["probability"]))
        self.stop = tk.StringVar()
        self.seed = tk.StringVar(value="8")
        self.period = tk.StringVar(value=str(rules["rival"]["move_period"]))
        self.max_expansions = tk.StringVar(value=str(rules["simulation"]["planning_max_expansions"]))
        self.planning_seconds = tk.StringVar(value=str(rules["simulation"]["planning_max_seconds"]))
        self.fragile_stop = tk.StringVar(value=f"P{rules['fragile']['stop_id']}")
        self.flags = {key: tk.BooleanVar(value=rules[key]["enabled"])
                      for key in ("fog", "tolls", "fragile", "rival")}
        selected = (rules["simulation"].get("tactical_horizon", 1),
                    rules["simulation"].get("threat_detours", False))
        initial_policy = next((name for name, options in POLICIES.items() if options == selected), "one_turn")
        self.overview = read_results("policy_overview.json")
        self.project_snapshot = self.read_project_snapshot()
        self.project_rival = tk.BooleanVar(
            value=self.project_snapshot.get("rival_enabled", True) if self.project_snapshot else True)
        self.project_messages = queue.Queue()
        self.project_running = False
        if self.overview and self.overview.get("best_tested_policy") in POLICIES:
            initial_policy = self.overview["best_tested_policy"]
        self.policy = tk.StringVar(value=POLICY_LABELS[initial_policy])
        self.controls = {}
        self.metric_labels = {}
        self.outcome_labels = {}

        root.title("Autonomous Delivery Lab | City ba0a4959")
        width = min(1380, root.winfo_screenwidth() - 36)
        height = min(850, root.winfo_screenheight() - 78)
        root.geometry(f"{width}x{height}+10+10")
        root.minsize(min(1000, width), min(630, height))
        root.configure(bg=BG)
        self.configure_styles(root)

        outer = tk.Frame(root, bg=BG, padx=15, pady=10)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)
        self.header(outer)

        body = tk.Frame(outer, bg=BG)
        body.grid(row=1, column=0, sticky="nsew", pady=(10, 9))
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        left = panel(body, bg=PLANNER_PANEL, padx=12, pady=9)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        center = tk.Frame(body, bg=BG)
        center.grid(row=0, column=1, sticky="nsew")
        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=2, sticky="ns", padx=(10, 0))
        self.planner(left)
        self.map_panel(center)
        self.results_panel(right)

        footer = tk.Canvas(outer, bg=PANEL, height=24, highlightbackground=BORDER, highlightthickness=1)
        footer.grid(row=2, column=0, sticky="ew")
        light_surface(footer, lambda size: panel_light(size, span=(0.46, 1.55), strength=0.9),
                      lambda w, h: footer.coords(footer_stamp, w / 2, h / 2))
        footer_stamp = footer.create_text(0, 0, text=team_stamp(), fill=INK, font=(MONO, 9))
        self.policy.trace_add("write", lambda *_: self.refresh_batch())
        self.seed.trace_add("write", lambda *_: self.refresh_seed())
        self.refresh_batch()
        root.after(70, self.poll)

    @staticmethod
    def configure_styles(root):
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Courier.TCombobox", fieldbackground=BOARD, background=PANEL,
                        foreground=INK, arrowcolor=ROUTE, bordercolor=BORDER, padding=(5, 2))
        style.map("Courier.TCombobox", fieldbackground=[("readonly", BOARD)],
                  foreground=[("readonly", INK)], selectbackground=[("readonly", BOARD)],
                  selectforeground=[("readonly", INK)])
        style.configure("Courier.Horizontal.TScale", background=PURPLE, troughcolor=BOARD,
                        bordercolor=BORDER, lightcolor=PURPLE, darkcolor=PURPLE)
        style.configure("Comparison.Treeview", background=BOARD, fieldbackground=BOARD,
                        foreground=INK, rowheight=24, bordercolor=BORDER)
        style.configure("Comparison.Treeview.Heading", background=PLANNER_PANEL, foreground=INK)
        style.map("Comparison.Treeview", background=[("selected", "#503175")],
                  foreground=[("selected", INK)])
        root.option_add("*TCombobox*Listbox.background", PANEL)
        root.option_add("*TCombobox*Listbox.foreground", INK)
        root.option_add("*TCombobox*Listbox.selectBackground", PURPLE)

    def header(self, parent):
        title_font, subtitle_font = (FONT, 21, "bold"), (MONO, 9)
        title_height = tkfont.Font(root=parent, font=title_font).metrics("linespace")
        subtitle_height = tkfont.Font(root=parent, font=subtitle_font).metrics("linespace")
        height = max(43, title_height + subtitle_height)
        header = tk.Canvas(parent, bg=BG, height=height, highlightthickness=0)
        header.grid(row=0, column=0, sticky="ew")
        light_surface(header, lambda size: panel_light(size, span=(0.50, 1.10), center=(0.12, 0.04),
                                                       color="#492884", base=BG),
                      lambda width, height: header.coords(badge_slot, width - 1, height / 2))
        mid = height / 2
        header.create_oval(1, mid - 20, 42, mid + 20, fill=PURPLE, outline="")
        header.create_polygon(22, mid - 12, 34, mid + 7, 22, mid + 3, 10, mid + 7, fill=INK, outline="")
        header.create_oval(19, mid - 6, 25, mid, fill=TRAIL, outline="")
        header.create_text(53, title_height / 2, text="Autonomous Delivery Lab", fill=INK,
                           font=title_font, anchor="w")
        header.create_text(53, height - subtitle_height / 2, text="CS-370 / ROUTE PLANNING & SIMULATION",
                           fill=MUTED, font=subtitle_font, anchor="w")
        badge = panel(header, padx=10, pady=6)
        self.seed_badge = label(badge, "", mono=True, color=TRAIL)
        self.seed_badge.pack()
        badge_slot = header.create_window(0, 0, window=badge, anchor="e")
        self.refresh_seed()

    def refresh_seed(self):
        self.seed_badge.configure(text=f"SEED {self.seed.get()}  /  CITY ba0a4959")

    @staticmethod
    def button(parent, title, command, *, primary=False):
        return tk.Button(parent, text=title, command=command, bg=PURPLE if primary else "#302147",
                         activebackground="#ae76f6", foreground=INK, activeforeground="#ffffff",
                         disabledforeground=MUTED, relief="flat", borderwidth=0, padx=8, pady=4,
                         font=(FONT, 9, "bold"), cursor="hand2", highlightthickness=1,
                         highlightbackground=ACTIVE_BORDER if primary else PANEL,
                         highlightcolor=ACTIVE_BORDER)

    @staticmethod
    def read_project_snapshot():
        try:
            return json.loads((RESULTS / "experiments/project_comparison.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    @staticmethod
    def read_project_schedule():
        try:
            with (RESULTS / "tables/project_daily_trials.csv").open(
                    encoding="utf-8", newline="") as source:
                rows = [row for row in csv.DictReader(source) if row.get("configuration") == "C2"]
            if not rows:
                return []
            return json.loads(rows[-1].get("schedule_assignment", "[]"))
        except (OSError, ValueError, csv.Error):
            return []

    @staticmethod
    def read_project_schedule_status():
        """Return the solver's feasibility result for the displayed C2 schedule."""
        try:
            with (RESULTS / "tables/project_daily_trials.csv").open(
                    encoding="utf-8", newline="") as source:
                rows = [row for row in csv.DictReader(source)
                        if row.get("configuration") == "C2"]
            if not rows:
                return None
            value = rows[-1].get("schedule_success", "").strip().lower()
            return value == "true" if value in {"true", "false"} else None
        except (OSError, csv.Error):
            return None

    def section(self, container, title):
        label(container, title, mono=True, color=MUTED, bold=True,
              bg=container.cget("bg")).pack(anchor="w", pady=(5, 4))

    def planner(self, left):
        self.section(left, "PLANNER")
        algorithms = tk.Frame(left, bg=PLANNER_PANEL)
        algorithms.pack(fill="x")
        algorithms.columnconfigure((0, 1), weight=1)
        for index, (name, title) in enumerate(ALGORITHMS_UI.items()):
            button = self.button(algorithms, title, lambda key=name: self.algorithm.set(key))
            button.configure(pady=2)
            span = 2 if name == "weighted_astar" else 1
            button.grid(row=index // 2, column=index % 2, columnspan=span, sticky="ew", padx=2, pady=1)
            self.controls[name] = button
        self.algorithm.trace_add("write", lambda *_: self.refresh_algorithms())
        self.refresh_algorithms()

        self.section(left, "HEURISTIC")
        heuristics = ttk.Combobox(left, textvariable=self.heuristic,
                                  values=tuple(HEURISTIC_LABELS),
                                  width=23, state="readonly", style="Courier.TCombobox")
        heuristics.pack(fill="x")

        self.section(left, "WORLD PARAMETERS")
        fields = tk.Frame(left, bg=PLANNER_PANEL)
        fields.pack(fill="x")
        fields.columnconfigure((0, 1), weight=1)
        for index, (title, value) in enumerate((("Slip (0 to 1)", self.slip), ("Seed", self.seed),
                                                ("Rival interval", self.period), ("Move stop: i,r,c", self.stop),
                                                ("Max states", self.max_expansions),
                                                ("Search time (s)", self.planning_seconds))):
            row, col = divmod(index, 2)
            label(fields, title, size=8, color=MUTED, bg=PLANNER_PANEL).grid(
                row=row * 2, column=col, sticky="w", padx=2)
            tk.Entry(fields, textvariable=value, bg=BOARD, fg=INK, insertbackground=INK, width=12,
                     relief="flat", highlightbackground=BORDER, highlightcolor=ROUTE,
                     highlightthickness=1, font=(MONO, 10)).grid(
                         row=row * 2 + 1, column=col, sticky="ew", padx=2, pady=(1, 3), ipady=2)

        self.section(left, "TWISTS")
        switches = tk.Frame(left, bg=PLANNER_PANEL)
        switches.pack(fill="x")
        for index, (key, title) in enumerate((("fog", "Fog"), ("tolls", "Tolls"),
                                              ("fragile", "Fragile"), ("rival", "Interceptor"))):
            switch = tk.Frame(switches, bg=PLANNER_PANEL)
            switch.grid(row=index // 2, column=index % 2, sticky="w", padx=(0, 8))
            tk.Checkbutton(switch, text=title, variable=self.flags[key], bg=PLANNER_PANEL, fg=INK,
                           activebackground=PLANNER_PANEL, activeforeground=INK, selectcolor=BOARD,
                           borderwidth=0, font=(FONT, 9), highlightthickness=0).pack(side="left")
            if key == "fragile":
                ids = range(1, len(self.problem.delivery_stops) + 1)
                picker = ttk.Combobox(switch, values=tuple(f"P{i}" for i in ids), textvariable=self.fragile_stop,
                                      width=3, style="Courier.TCombobox")
                picker.pack(side="left")

        def refresh_fragile_picker(*_):
            picker.configure(state="readonly" if self.flags["fragile"].get() else "disabled")

        self.flags["fragile"].trace_add("write", refresh_fragile_picker)
        refresh_fragile_picker()

        self.section(left, "RIVAL STRATEGY")
        ttk.Combobox(left, values=tuple(POLICY_LABELS.values()), textvariable=self.policy,
                     state="readonly", width=23, style="Courier.TCombobox").pack(fill="x")
        action = tk.Canvas(left, width=1, height=48, bg=PLANNER_PANEL, highlightthickness=0)
        action.pack(fill="x", pady=(4, 0))
        self.run_button = self.button(action, "Plan and run route", self.run, primary=True)

        def position_button(width, height):
            action.coords(button_slot, width / 2, height / 2)
            action.itemconfigure(button_slot, width=max(1, width - 18))

        light_surface(action, action_light, position_button)
        button_slot = action.create_window(0, 0, window=self.run_button)

    def refresh_algorithms(self):
        for name, button in self.controls.items():
            selected = self.algorithm.get() == name
            button.configure(bg=PURPLE if selected else "#302147",
                             highlightbackground=ACTIVE_BORDER if selected else PLANNER_PANEL)

    def map_panel(self, center):
        center.columnconfigure(0, weight=1)
        center.rowconfigure(0, weight=1)
        board = panel(center)
        board.grid(row=0, column=0, sticky="nsew")
        self.canvas = tk.Canvas(board, bg=MAP_BG, highlightthickness=0, width=475, height=320)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())

        metrics = tk.Frame(center, bg=BG)
        metrics.grid(row=1, column=0, sticky="ew", pady=(8, 6))
        for col, (key, title, color) in enumerate((("cost", "TRAVEL COST", INK),
                                                   ("expanded", "PLAN NODES", INK),
                                                   ("tolls", "TOLL LEFT", TRAIL),
                                                   ("health", "PARCEL HEALTH", ROUTE),
                                                   ("replans", "SLIP REPLANS", ROUTE))):
            metrics.columnconfigure(col, weight=1, uniform="metrics")
            box = panel(metrics, padx=8, pady=4)
            box.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 4, 0))
            heading = label(box, title, mono=True, color=MUTED, size=8)
            heading.pack(anchor="w")
            if key == "health":
                self.health_heading = heading
            self.metric_labels[key] = label(box, "—", bold=True, mono=True, size=17, color=color)
            self.metric_labels[key].pack(anchor="w")

        playback = tk.Frame(center, bg=BG)
        playback.grid(row=2, column=0, sticky="ew")
        self.play_button = self.button(playback, "Play", self.toggle_replay)
        self.play_button.configure(state="disabled")
        self.play_button.pack(side="left")
        self.slider = ttk.Scale(playback, from_=0, to=0, state="disabled", command=self.seek,
                                style="Courier.Horizontal.TScale")
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.frame_label = label(playback, "Step 0", bg=BG, mono=True, color=MUTED, width=15, anchor="e")
        self.frame_label.pack(side="right")
        self.compare_button = self.button(playback, "Compare planners", self.compare_planners)
        self.compare_button.pack(side="right")

    def results_panel(self, right):
        self.button(right, "Ask Delivery AI", self.open_assistant, primary=True).pack(
            fill="x", pady=(0, 8)
        )
        batch = panel(right, padx=10, pady=7)
        batch.pack(fill="x")
        self.section(batch, "SAVED RIVAL GAMES")
        self.batch_source = label(batch, color=MUTED, justify="left", anchor="w", width=26)
        self.batch_source.pack(fill="x")
        scores = tk.Frame(batch, bg=PANEL)
        scores.pack(fill="x", pady=(6, 2))
        for col, (key, title, color) in enumerate((("win", "WIN", GREEN), ("draw", "DRAW", INK),
                                                   ("loss", "LOSS", RIVAL))):
            scores.columnconfigure(col, weight=1, uniform="score")
            box = tk.Frame(scores, bg="#2d2045", padx=4, pady=3)
            box.grid(row=0, column=col, sticky="ew", padx=2)
            self.outcome_labels[key] = label(box, "—", color=color, size=16, bold=True, bg="#2d2045")
            self.outcome_labels[key].pack()
            label(box, title, size=8, color=MUTED, mono=True, bg="#2d2045").pack()

        project_card = panel(right, padx=10, pady=7)
        project_card.pack(fill="x", pady=(8, 0))
        self.section(project_card, "FLEET / RISK SNAPSHOT")
        snapshot = self.project_snapshot
        if snapshot:
            configurations = snapshot.get("configurations", {})
            c2 = configurations.get("C2", {})
            on_time = c2.get("on_time_rate", {}).get("rate")
            schedule_rate = c2.get("schedule_success_rate", {}).get("rate")
            risk_query = snapshot.get("risk_route_comparison", {}).get("delay_probability")
            description = (f"C2 schedule {schedule_rate:.0%} · on time {on_time:.0%}\n"
                           f"Delay risk {risk_query:.1%} · {snapshot.get('days', 0)} seeded days"
                           if on_time is not None and schedule_rate is not None and risk_query is not None
                           else "Saved project metrics are incomplete.")
        else:
            description = "Run the project control evaluation to populate schedule and risk results."
        self.project_status = label(project_card, description, color=MUTED, justify="left", anchor="w")
        self.project_status.pack(fill="x")
        project_toggle = tk.Checkbutton(
            project_card, text="Enable rival in project run", variable=self.project_rival,
            bg=PANEL, fg=INK, activebackground=PANEL, activeforeground=INK,
            selectcolor=BOARD, borderwidth=0, font=(FONT, 8), highlightthickness=0)
        project_toggle.pack(anchor="w", pady=(4, 0))
        self.project_run_button = self.button(
            project_card, "Run 10-day project comparison", self.run_project_evaluation)
        self.project_run_button.pack(fill="x", pady=(4, 0))
        self.button(project_card, "Project control details", self.open_project_snapshot).pack(
            fill="x", pady=(6, 0))

        replay_panel = panel(right)
        replay_panel.pack(fill="both", expand=True, pady=(8, 0))
        replay = tk.Frame(replay_panel, bg=PANEL, padx=10, pady=7)
        replay.pack(fill="x")
        self.section(replay, "CURRENT RUN")
        self.run_status = label(replay, "Ready to simulate", wraplength=186, justify="left",
                                anchor="w", color=TRAIL, size=10, bold=True)
        self.run_status.pack(fill="x", pady=(2, 6))
        self.run_details = label(replay, "Plan and run to see deliveries,\nslips and rival activity.",
                                 wraplength=186, justify="left", anchor="w", color=MUTED)
        self.run_details.pack(fill="x")
        self.section(replay, "MAP KEY")
        for text, color in (("Dashed purple   Initial plan", ROUTE), ("Solid cyan   Travelled path", TRAIL),
                            ("Pink triangle   Interceptor", RIVAL), ("Green stop   Delivered", GREEN),
                            ("Hatched cell   Blocked", MUTED)):
            label(replay, text, color=color, size=8).pack(anchor="w")
        saved = read_results("game_summary.json")
        search = saved["pruning"].get("depth_3/ordered_True") if saved else None
        if search:
            self.section(replay, "SAVED TREE SEARCH")
            label(replay, "Depth 3 · mean visited nodes", color=MUTED, size=8).pack(anchor="w")
            maximum = max(search["minimax_nodes"]["mean"], search["alphabeta_nodes"]["mean"])
            if maximum:
                for key, title, color in (("minimax_nodes", "Minimax", ROUTE),
                                          ("alphabeta_nodes", "Alpha-Beta", TRAIL)):
                    value = search[key]["mean"]
                    label(replay, f"{title}   {value:.1f}", size=8, anchor="w").pack(fill="x", pady=(3, 0))
                    bar = tk.Canvas(replay, width=168, height=5, bg="#342849", highlightthickness=0)
                    bar.pack(anchor="w", pady=(1, 2))
                    bar.create_rectangle(0, 0, 168 * value / maximum, 5, fill=color, outline="")
        corner = tk.Canvas(replay_panel, width=1, height=28, bg=PANEL, highlightthickness=0)
        corner.pack(fill="both", expand=True)
        light_surface(corner, lambda size: panel_light(size, span=(0.76, 0.60), strength=0.94))

    def open_assistant(self):
        window = tk.Toplevel(self.root, bg=BG)
        window.title("Delivery Control Tower Assistant")
        window.transient(self.root)
        window.geometry("700x620")
        window.minsize(520, 420)

        content = panel(window, padx=12, pady=10)
        content.pack(fill="both", expand=True, padx=10, pady=10)
        label(content, "Delivery Control Tower Assistant", size=15, bold=True).pack(anchor="w")
        label(
            content,
            "Ask for a route, delivery simulation, schedule, or risk estimate. "
            "Runs locally with Qwen3; longer requests may take a while.",
            color=MUTED,
            wraplength=650,
            justify="left",
        ).pack(anchor="w", pady=(3, 8))

        transcript_frame = tk.Frame(content, bg=BOARD)
        transcript_frame.pack(fill="both", expand=True)
        transcript = tk.Text(
            transcript_frame,
            wrap="word",
            bg=BOARD,
            fg=INK,
            insertbackground=INK,
            relief="flat",
            padx=10,
            pady=8,
            font=(FONT, 10),
            state="disabled",
        )
        transcript.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(transcript_frame, orient="vertical", command=transcript.yview)
        scroll.pack(side="right", fill="y")
        transcript.configure(yscrollcommand=scroll.set)

        status = label(content, "Ready", color=TRAIL, anchor="w")
        status.pack(fill="x", pady=(7, 3))
        entry = tk.Text(
            content,
            height=4,
            wrap="word",
            bg=BOARD,
            fg=INK,
            insertbackground=INK,
            relief="flat",
            padx=8,
            pady=6,
            font=(FONT, 10),
        )
        entry.pack(fill="x")
        send_button = self.button(content, "Send request", lambda: send(), primary=True)
        send_button.pack(anchor="e", pady=(7, 0))
        responses = queue.Queue()

        def append(text):
            transcript.configure(state="normal")
            transcript.insert("end", text + "\n\n")
            transcript.see("end")
            transcript.configure(state="disabled")

        def send(event=None):
            prompt = entry.get("1.0", "end").strip()
            if not prompt or str(send_button.cget("state")) == "disabled":
                return "break"
            entry.delete("1.0", "end")
            append(f"You: {prompt}")
            status.configure(text="Qwen3 is selecting and running a tool…", fg=TRAIL)
            send_button.configure(state="disabled")

            def worker():
                try:
                    from src.llm.dispatcher import dispatch_request
                    responses.put(dispatch_request(prompt))
                except Exception as error:
                    responses.put({"success": False, "error": f"{type(error).__name__}: {error}"})

            Thread(target=worker, daemon=True).start()
            poll_response()
            return "break"

        def poll_response():
            try:
                result = responses.get_nowait()
            except queue.Empty:
                if window.winfo_exists():
                    window.after(150, poll_response)
                return
            send_button.configure(state="normal")
            status.configure(text="Ready", fg=TRAIL)
            if result.get("success"):
                append("Assistant: " + (result.get("response") or "Request completed."))
            else:
                append("Assistant error: " + result.get("error", "Request failed."))
            for entry_result in result.get("tool_log", []):
                tool_result = entry_result.get("result", {})
                if entry_result.get("tool") == "plan_route" and isinstance(tool_result.get("result"), dict):
                    route = tool_result["result"]
                    tool_result = {
                        "success": tool_result.get("success"),
                        "status": route.get("status"),
                        "algorithm": route.get("algorithm"),
                        "heuristic": route.get("heuristic"),
                        "total_cost": route.get("total_cost"),
                        "nodes_expanded": route.get("nodes_expanded"),
                    }
                append(
                    f"Tool {entry_result.get('tool')}:\n"
                    + json.dumps(tool_result, indent=2, ensure_ascii=False, default=str)
                )

        entry.bind("<Control-Return>", send)
        entry.focus_set()

    def open_project_snapshot(self):
        snapshot = self.read_project_snapshot()
        if not snapshot:
            self.project_status.configure(text="No saved project run yet. Run python -m src.project_control --days 10.")
            return
        window = tk.Toplevel(self.root, bg=BG)
        window.title("Project Control Results")
        window.transient(self.root)
        window.geometry("760x560")
        content = panel(window, padx=14, pady=12)
        content.pack(fill="both", expand=True, padx=10, pady=10)
        label(content, "Seeded C0 / C1 / C2 comparison", size=15, bold=True).pack(anchor="w")
        label(content, f"Instance {snapshot.get('instance_id')} · {snapshot.get('days')} days · "
                       f"seed {snapshot.get('base_seed')} · rival "
                       f"{'enabled' if snapshot.get('rival_enabled', True) else 'disabled'}",
              color=MUTED).pack(anchor="w", pady=(2, 10))
        for name, summary in snapshot.get("configurations", {}).items():
            rate = summary.get("on_time_rate", {})
            cost = summary.get("total_route_cost", {})
            intercepted = summary.get("rival_interceptions", {})
            schedules = summary.get("schedule_success_rate") or {}
            schedule_text = f"{schedules.get('rate', 0):.0%}" if schedules else "n/a"
            text = (f"{name}   on-time {rate.get('rate', 0):.0%} "
                    f"[Wilson {rate.get('low', 0):.0%}, {rate.get('high', 0):.0%}]   "
                    f"route cost {cost.get('mean', 0):.1f} "
                    f"[95% {cost.get('low', 0):.1f}, {cost.get('high', 0):.1f}]   "
                    f"interceptions {intercepted.get('mean', 0):.2f}   "
                    f"schedule {schedule_text}")
            label(content, text, mono=True, color=TRAIL if name == "C2" else INK,
                  wraplength=700, justify="left", anchor="w").pack(fill="x", pady=5)
        comparison = snapshot.get("risk_route_comparison", {})
        label(content, f"Risk query P(delay | rain, rush, congestion): "
                       f"{comparison.get('delay_probability', 0):.1%} · "
                       f"Route changed: {comparison.get('route_changed', False)}",
              color=ROUTE, bold=True).pack(anchor="w", pady=(8, 3))
        label(content, "Configured disruptions: " + ", ".join(
            event.get("type", "unknown") for event in snapshot.get("assumptions", {}).get("disruptions", [])),
              color=MUTED, wraplength=700, justify="left").pack(anchor="w", pady=3)
        schedule = self.read_project_schedule()
        label(content, "Latest C2 parcel schedule", size=10, bold=True).pack(anchor="w", pady=(10, 4))
        schedule_valid = self.read_project_schedule_status()
        if schedule_valid is True:
            validation_text = "Constraint check: PASS — CSP solver found a complete valid assignment (0 violations)."
            validation_color = GREEN
        elif schedule_valid is False:
            validation_text = "Constraint check: FAIL — the latest C2 schedule was not solved successfully."
            validation_color = RIVAL
        else:
            validation_text = "Constraint check unavailable — run the project comparison to save a result."
            validation_color = MUTED
        label(content, validation_text, color=validation_color, bold=True,
              wraplength=700, justify="left", anchor="w").pack(fill="x", pady=(0, 5))
        schedule_groups = {}
        for row in schedule:
            key = (row["time_slot"] + 1, row["vehicle_id"])
            schedule_groups.setdefault(key, []).append(row)
        if schedule_groups:
            table = ttk.Treeview(content, columns=("Slot", "Vehicle", "Parcels", "Stops"),
                                 show="headings", height=min(8, len(schedule_groups)))
            for column, width in (("Slot", 65), ("Vehicle", 90), ("Parcels", 250), ("Stops", 150)):
                table.heading(column, text=column)
                table.column(column, width=width, anchor="w")
            table.pack(fill="x", expand=False)
            for (slot, vehicle), items in sorted(schedule_groups.items()):
                table.insert("", "end", values=(slot, vehicle,
                             ", ".join(item["parcel_id"] for item in items),
                             ", ".join(sorted({item["destination"] for item in items}))))
        else:
            label(content, "No saved C2 schedule is available yet.", color=MUTED).pack(anchor="w")
        label(content, team_stamp(), color=MUTED, size=8, mono=True).pack(side="bottom", pady=(10, 0))

    def run_project_evaluation(self):
        if self.project_running:
            return
        enabled = self.project_rival.get()
        self.project_running = True
        self.project_run_button.configure(state="disabled")
        self.project_status.configure(
            text=f"Running 10 seeded days · rival {'enabled' if enabled else 'disabled'}…")

        def worker():
            try:
                from src.project_control import run_project
                from src.project_report import build_report
                from src.world import ROOT
                result = run_project(10, rival_enabled=enabled)
                mode = "rival_on" if enabled else "rival_off"
                report = build_report(ROOT / f"output/pdf/semester_project_report_{mode}.pdf")
                self.project_messages.put((result, report, enabled, None))
            except Exception as error:
                self.project_messages.put((None, None, enabled, error))

        def poll_result():
            try:
                result, report, rival_state, error = self.project_messages.get_nowait()
            except queue.Empty:
                if self.root.winfo_exists():
                    self.root.after(250, poll_result)
                return
            self.project_running = False
            self.project_run_button.configure(state="normal")
            if error is not None:
                self.project_status.configure(text=f"Project run failed: {error}")
            else:
                self.project_snapshot = self.read_project_snapshot()
                self.project_status.configure(
                    text=f"Saved 10-day comparison · rival {'enabled' if rival_state else 'disabled'}\n"
                         f"Report: {report.name}")

        Thread(target=worker, daemon=True).start()
        self.root.after(250, poll_result)

    def selected_policy(self):
        return next(name for name, title in POLICY_LABELS.items() if title == self.policy.get())

    def refresh_batch(self):
        if not hasattr(self, "batch_source"):
            return
        name = self.selected_policy()
        data = self.overview or read_results("policy_comparison_4000_30.json")
        if not data or name not in data["outcomes"]:
            data = read_results("policy_comparison_3000_30.json")
        rates = data["outcomes"][name]["rates"] if data and name in data["outcomes"] else None
        if rates:
            period = data["rules"]["rival"]["move_period"]
            batch = f"Batch {data['scenario_start']}" if "scenario_start" in data else "Two test batches"
            info = f"{rates['win']['n']} paired · 22% slip\n{batch} · rival every {period}"
        else:
            summary = read_results("game_summary.json")
            rates = summary["outcomes"]["0.22"]["outcomes"] if summary and name == "one_turn" else None
            info = f"{rates['win']['n']} original scenarios · 22% slip" if rates else "No saved batch for this policy"
        self.batch_source.configure(text=info)
        for key, widget in self.outcome_labels.items():
            widget.configure(text=str(rates[key]["count"]) if rates else "—")

    def planning_settings(self):
        try:
            max_expansions = int(self.max_expansions.get().replace(",", ""))
            planning_seconds = float(self.planning_seconds.get())
        except ValueError as error:
            raise ValueError("Enter a whole number for Max states and a number for Search time.") from error
        stop = tuple(int(part.strip()) for part in self.stop.get().split(",")) if self.stop.get().strip() else None
        if stop is not None and len(stop) != 3:
            raise ValueError("Enter a stop ID, row, and column such as 2, 1, 15.")
        return dict(stop_change=stop, fog=self.flags["fog"].get(), tolls=self.flags["tolls"].get(),
                    fragile=self.flags["fragile"].get(), fragile_stop_id=int(self.fragile_stop.get()[1:]),
                    planning_max_expansions=max_expansions, planning_max_seconds=planning_seconds)

    def set_busy(self, busy):
        self.busy = busy
        state = "disabled" if busy else "normal"
        self.run_button.configure(state=state)
        self.compare_button.configure(state=state)

    def run(self):
        if self.busy:
            return
        try:
            slip, seed, period = float(self.slip.get()), int(self.seed.get()), int(self.period.get())
            settings = self.planning_settings()
        except ValueError as error:
            self.run_status.configure(text=str(error))
            return
        self.stop_replay()
        self.set_busy(True)
        self.run_status.configure(text="Planning and simulating…")
        self.run_details.configure(text="")
        rival = self.flags["rival"].get()
        algorithm, heuristic = self.algorithm.get(), self.heuristic.get()
        horizon, detours = POLICIES[self.selected_policy()]

        def worker():
            try:
                result = run_demo(algorithm, slip, **settings, rival=rival, seed=seed, rival_period=period,
                                  tactical_horizon=horizon, threat_detours=detours, heuristic=heuristic)
                self.messages.put(result)
            except Exception as error:
                self.messages.put(error)

        Thread(target=worker, daemon=True).start()

    def compare_planners(self):
        if self.busy:
            return
        try:
            settings = self.planning_settings()
        except ValueError as error:
            self.run_status.configure(text=str(error))
            return
        self.stop_replay()
        self.set_busy(True)
        cases = [(algorithm, heuristic) for algorithm in ALGORITHMS_UI
                 for heuristic in (HEURISTIC_LABELS if algorithm in HEURISTIC_ALGORITHMS else ("zero",))]

        window = tk.Toplevel(self.root, bg=BG)
        window.title("Compare route planners")
        window.transient(self.root)
        window.geometry("740x575")
        window.minsize(595, 330)
        content = panel(window, padx=12, pady=10)
        content.pack(fill="both", expand=True, padx=10, pady=10)
        label(content, "Initial route comparison", size=14, bold=True).pack(anchor="w")
        label(content, f"Same starting map and stops · {settings['planning_max_expansions']:,} states"
                       f" · {settings['planning_max_seconds']:g} s per search", color=MUTED).pack(anchor="w")
        status = label(content, f"Testing 0 of {len(cases)}…", color=TRAIL)
        status.pack(anchor="w", pady=(5, 5))
        frame = tk.Frame(content, bg=PANEL)
        frame.pack(fill="both", expand=True)
        columns = (("Algorithm", 110, "w"), ("Heuristic", 105, "w"), ("Time (ms)", 82, "e"),
                   ("Expanded", 82, "e"), ("Route cost", 82, "e"), ("Result", 123, "w"))
        names = tuple(name for name, _, _ in columns)
        table = ttk.Treeview(frame, columns=names, show="headings", style="Comparison.Treeview")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        table.pack(side="left", fill="both", expand=True)
        for name, width, anchor in columns:
            table.heading(name, text=name, anchor=anchor)
            table.column(name, width=width, minwidth=65, anchor=anchor)
        label(content, team_stamp(), size=8, mono=True, color=MUTED).pack(pady=(7, 0))

        messages = queue.Queue()
        cancelled = Event()
        outcomes = {"success": "Route found", "expansion_limit": "State limit",
                    "timeout": "Time limit", "cutoff": "Depth limit"}

        def close():
            cancelled.set()
            window.destroy()

        def worker():
            try:
                _, _, belief, limits = prepare_demo_plan(**settings)
                for algorithm, heuristic in cases:
                    if cancelled.is_set():
                        break
                    result = plan_route(belief, algorithm=algorithm, heuristic=heuristic,
                                        limits=limits, measure_memory=False)
                    messages.put(result)
            except Exception as error:
                messages.put(error)
            finally:
                messages.put(None)

        def update():
            while not messages.empty():
                result = messages.get_nowait()
                if result is None:
                    self.set_busy(False)
                    return
                if cancelled.is_set():
                    continue
                if isinstance(result, Exception):
                    status.configure(text=str(result), fg=RIVAL)
                    continue
                cost = f"{result.total_cost:g}" if result.status == "success" else "—"
                table.insert("", "end", values=(
                    ALGORITHMS_UI[result.algorithm], HEURISTIC_LABELS.get(result.heuristic, "None"),
                    f"{result.runtime_seconds * 1000:.2f}", f"{result.nodes_expanded:,}", cost,
                    outcomes.get(result.status, result.status.replace("_", " ").capitalize()),
                ))
                count = len(table.get_children())
                status.configure(text=f"Tested {count} of {len(cases)}")
            self.root.after(70, update)

        window.protocol("WM_DELETE_WINDOW", close)
        Thread(target=worker, daemon=True).start()
        self.root.after(70, update)

    def poll(self):
        try:
            result = self.messages.get_nowait()
        except queue.Empty:
            result = None
        if result is not None:
            self.set_busy(False)
            if isinstance(result, Exception):
                self.run_status.configure(text=str(result))
            else:
                self.problem, run_rules, self.plan, self.episode = result
                self.slider.configure(to=len(self.episode["trace"]), state="normal")
                self.frame_index.set(len(self.episode["trace"]))
                self.slider.set(self.frame_index.get())
                self.play_button.configure(state="normal" if self.episode["trace"] else "disabled")
                self.run_status.configure(text=f"{self.episode['status'].upper()} · "
                                               f"{self.episode['reason'].replace('_', ' ')}")
                self.run_details.configure(text=(
                    f"Seed {self.episode['seed']} · {run_rules['slip']['probability']:.0%} slip\n"
                    f"Delivered {len(self.episode['delivered_stops'])}/{len(self.problem.delivery_stops)}"
                    f" · {self.episode['steps']} turns\n"
                    f"{self.episode['slips']} slips · {self.episode['threat_detours']} detours\n"
                    f"{self.episode['game_nodes']:,} rival game nodes"))
                self.draw()
        self.root.after(70, self.poll)

    def seek(self, value):
        self.frame_index.set(round(float(value)))
        self.draw()

    def stop_replay(self):
        if self.replay_job is not None:
            self.root.after_cancel(self.replay_job)
            self.replay_job = None
        self.play_button.configure(text="Play")

    def toggle_replay(self):
        if self.replay_job is not None:
            self.stop_replay()
        elif self.episode and self.episode["trace"]:
            if self.frame_index.get() >= len(self.episode["trace"]):
                self.slider.set(0)
                self.seek(0)
            self.play_button.configure(text="Pause")
            self.replay_job = self.root.after(120, self.advance)

    def advance(self):
        self.replay_job = None
        index = min(self.frame_index.get() + 1, len(self.episode["trace"]))
        self.slider.set(index)
        self.seek(index)
        if index < len(self.episode["trace"]):
            self.replay_job = self.root.after(120, self.advance)
        else:
            self.stop_replay()

    def draw(self):
        c = self.canvas
        c.delete("all")
        rows, cols = self.problem.grid.shape
        width, height = c.winfo_width(), c.winfo_height()
        if min(width, height) < 60:
            return
        padding, header, legend, ruler = 10, 24, 24, 21
        cell = min((width - 2 * padding - ruler) / cols, (height - header - legend - ruler) / rows)
        x = (width + ruler - cols * cell) / 2
        y = (height + header - legend + ruler - rows * cell) / 2
        right, bottom = x + cols * cell, y + rows * cell
        c.create_text(12, 13, text=f"CITY {rows} × {cols}  /  REPLAY", anchor="w", fill=MUTED,
                      font=(MONO, 10, "bold"))
        trace = self.episode["trace"] if self.episode else []
        index = min(self.frame_index.get(), len(trace))
        frame = trace[index - 1] if index else None
        rival = frame["rival_position"] if frame else self.episode["initial_rival_position"] if self.episode else None
        travel = [self.problem.start] + [item["state"]["position"] for item in trace[:index]]
        if rival is not None:
            c.create_text(width - 12, 13, text=f"Interceptor · {distance(travel[-1], rival)} cells",
                          anchor="e", fill=RIVAL, font=(FONT, 9))

        c.create_rectangle(x - ruler, y - ruler, right, y, fill=MAP_RULER, outline="")
        c.create_rectangle(x - ruler, y, x, bottom, fill=MAP_RULER, outline="")
        axis_font = (MONO, -max(6, min(15, round(cell * 0.76))), "bold")
        c.create_text(x - ruler / 2, y - ruler / 2, text="R/C", fill=MUTED, font=(MONO, -9, "bold"))
        for col in range(cols):
            c.create_text(x + (col + 0.5) * cell, y - ruler / 2, text=str(col), fill=INK, font=axis_font)
        for row in range(rows):
            c.create_text(x - ruler / 2, y + (row + 0.5) * cell, text=str(row), fill=INK, font=axis_font)
            for col in range(cols):
                terrain = int(self.problem.grid[row, col])
                left, top = x + col * cell, y + row * cell
                c.create_rectangle(left, top, left + cell, top + cell, fill=TERRAIN[terrain + 1][1],
                                   outline=MAP_GRID, width=0.75)
                if terrain == -1:
                    c.create_line(left + 0.15 * cell, top + 0.65 * cell,
                                  left + 0.65 * cell, top + 0.15 * cell, fill=MAP_HATCH)
                    c.create_line(left + 0.35 * cell, top + 0.85 * cell,
                                  left + 0.85 * cell, top + 0.35 * cell, fill=MAP_HATCH)
        c.create_rectangle(x, y, right, bottom, outline=MAP_GRID, width=1.25)

        slot = min(72, (width - 2 * padding) / len(TERRAIN))
        legend_x, legend_y = (width - slot * len(TERRAIN)) / 2, bottom + legend / 2
        for i, (name, color) in enumerate(TERRAIN):
            left = legend_x + i * slot
            c.create_rectangle(left, legend_y - 5, left + 10, legend_y + 5, fill=color, outline=MAP_GRID)
            c.create_text(left + 15, legend_y, text=name, anchor="w", fill=INK, font=(FONT, 8))

        def midpoint(position):
            return x + (position[1] + 0.5) * cell, y + (position[0] + 0.5) * cell

        planned_points = [midpoint(state.position) for state in self.plan.states] if self.plan else []
        travelled_points = [midpoint(position) for position in travel]
        agent_point = travelled_points[-1]
        rival_point = midpoint(rival) if rival is not None else None
        glow = draw_map_glow((width, height), planned_points, travelled_points, agent_point, rival_point, cell)
        self.glow_image = ImageTk.PhotoImage(glow, master=c)
        c.create_image(0, 0, image=self.glow_image, anchor="nw")
        for points, color, edge, dash in ((planned_points, ROUTE, "#503175", (4, 4)),
                                           (travelled_points, TRAIL, "#184659", None)):
            if len(points) >= 2:
                coords = [coordinate for point in points for coordinate in point]
                line_width = max(1.75, cell * 0.17)
                c.create_line(*coords, fill=edge, width=line_width + 1.5, dash=dash, joinstyle="round")
                c.create_line(*coords, fill=color, width=line_width, dash=dash, joinstyle="round")
        delivered = set(frame["state"]["delivered_stops"]) if frame else set()
        for stop_id, location in enumerate(self.problem.delivery_stops, 1):
            px, py = midpoint(location)
            color = GREEN if stop_id in delivered else "#ead7ff"
            r = cell * 0.49
            c.create_oval(px - r, py - r, px + r, py + r, fill=color, outline=BOARD, width=1.25)
            c.create_text(px, py, text=str(stop_id), fill=BOARD,
                          font=(MONO, -max(7, round(cell * 0.81)), "bold"))
        px, py = agent_point
        r = cell * 0.39
        c.create_oval(px - r, py - r, px + r, py + r, fill=PURPLE, outline="#fff6ff", width=1.4)
        if rival_point is not None:
            px, py = rival_point
            c.create_polygon(px, py - r, px + r, py + r, px - r, py + r, fill=RIVAL, outline="#ffbdd0")
        event = " · slip" if frame and frame["slipped"] else ""
        self.frame_label.configure(text=f"{index}/{len(trace)}{event}")
        fragile = self.problem.fragile_rules
        if fragile is None:
            title, value, color = "PARCEL HEALTH", "Off", MUTED
        else:
            health = frame["state"]["fragile_health"] if frame else fragile.initial_health
            title = f"P{fragile.stop_id} HEALTH"
            value = f"{health}/{fragile.initial_health}"
            color = RIVAL if health <= fragile.damage_per_entry else ROUTE
            if fragile.stop_id in delivered:
                title, color = f"P{fragile.stop_id} DELIVERED", GREEN
            elif health == 0:
                title = f"P{fragile.stop_id} BROKEN"
        self.health_heading.configure(text=title)
        self.metric_labels["health"].configure(text=value, fg=color)

        tolls = frame["state"]["remaining_budget"] if frame else self.problem.toll_rules.initial_budget
        values = {"cost": f"{sum(t['movement_cost'] for t in trace[:index]):g}" if self.episode else "—",
                  "expanded": f"{self.plan.nodes_expanded:,}" if self.plan else "—",
                  "tolls": str(tolls),
                  "replans": str(sum(t["replan_reason"] == "slip" for t in trace[:index]))}
        for key, text in values.items():
            self.metric_labels[key].configure(text=text)


def main():
    root = tk.Tk()
    DeliveryUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
