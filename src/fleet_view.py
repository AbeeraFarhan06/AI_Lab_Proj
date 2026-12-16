"""Fleet day view (Task 4): one simulated control-tower day on the map.

Shows the 5 delivery stops (S1-S5, the OEL addresses) with how many of the
day's parcels go to each, the risk of every cell (P(delay | cell) from the
Bayesian network), the public-event area, and, for a chosen time slot, the
trips of every vehicle (cells driven), the rival's cells, the disruption of
that slot and its reschedule. Opened from the dashboard's fleet card.
"""
from __future__ import annotations

import queue
import tkinter as tk
from collections import Counter
from threading import Thread
from tkinter import ttk

from src.branding import team_stamp

BG, PANEL, INK, MUTED = "#100922", "#201633", "#ede6ff", "#c0b0db"
GREEN, RIVAL, ORANGE = "#59dfad", "#ff7899", "#f5a524"
TERRAIN = {-1: "#332943", 0: "#504771", 1: "#2d6251", 2: "#784967", 3: "#345c83"}
VEHICLE_COLORS = ["#69e6fb", "#ffd166", "#c18cff", "#7bed9f", "#ff9f68"]
FONT, MONO = "Segoe UI", "Consolas"
CELL = 21          # recomputed from the screen size when the window opens
_TOWERS = {}


def _tower(rival):
    from src.project_control import ControlTower
    if rival not in _TOWERS:
        _TOWERS[rival] = ControlTower(rival)
    return _TOWERS[rival]


def _label(parent, text="", size=9, color=INK, bold=False, mono=False, **options):
    return tk.Label(parent, text=text, bg=options.pop("bg", PANEL), fg=color,
                    font=(MONO if mono else FONT, size, "bold" if bold else "normal"), **options)


def _blend(hex_color, red_share):
    """Tint a terrain colour toward red by ``red_share`` (0-1)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    r = int(r + (230 - r) * red_share)
    g = int(g * (1 - red_share * 0.7))
    b = int(b * (1 - red_share * 0.7))
    return f"#{r:02x}{g:02x}{b:02x}"


class FleetDayWindow:
    def __init__(self, master):
        global CELL
        self.window = tk.Toplevel(master, bg=BG)
        self.window.title("Fleet day view - Task 4 control tower")
        # Fit the map to the screen (laptops with display scaling are short).
        screen_w, screen_h = self.window.winfo_screenwidth(), self.window.winfo_screenheight()
        CELL = max(11, min(21, (screen_h - 230) // 29, (screen_w - 760) // 29))
        self.window.geometry(f"{min(1460, screen_w - 40)}x{min(900, screen_h - 80)}+10+10")
        self.results = queue.Queue()
        self.day = None
        self.slot = tk.IntVar(value=0)
        self.config_var = tk.StringVar(value="C2")
        self.seed_var = tk.StringVar(value="458060")
        self.rival_var = tk.BooleanVar(value=True)
        self.risk_var = tk.BooleanVar(value=True)
        self._build()
        self._draw()

    # ------------------------------------------------------------- layout
    def _build(self):
        w = self.window
        w.columnconfigure(1, weight=1)
        w.rowconfigure(0, weight=1)
        left = tk.Frame(w, bg=PANEL, padx=12, pady=10)
        left.grid(row=0, column=0, sticky="ns", padx=(10, 6), pady=10)
        _label(left, "FLEET DAY", 11, bold=True, mono=True).pack(anchor="w")
        _label(left, "57 parcels go to 5 stops\n(S1-S5 = the OEL addresses).", 9, MUTED,
               justify="left").pack(anchor="w", pady=(2, 10))
        _label(left, "Configuration", 9, MUTED).pack(anchor="w")
        for name, text in (("C0", "C0  planner only"), ("C1", "C1  + CSP schedule"),
                           ("C2", "C2  + risk-aware costs")):
            tk.Radiobutton(left, text=text, value=name, variable=self.config_var, bg=PANEL, fg=INK,
                           selectcolor=BG, activebackground=PANEL, activeforeground=INK,
                           font=(FONT, 9)).pack(anchor="w")
        _label(left, "Day seed", 9, MUTED).pack(anchor="w", pady=(8, 0))
        tk.Entry(left, textvariable=self.seed_var, width=12, bg=BG, fg=INK,
                 insertbackground=INK, relief="flat", font=(MONO, 10)).pack(anchor="w")
        for text, var in (("Rival on", self.rival_var), ("Show risk on map", self.risk_var)):
            tk.Checkbutton(left, text=text, variable=var, bg=PANEL, fg=INK, selectcolor=BG,
                           activebackground=PANEL, activeforeground=INK, font=(FONT, 9),
                           command=self._draw).pack(anchor="w", pady=(6, 0))
        self.run_button = tk.Button(left, text="Run day", command=self._run, bg="#955af0",
                                    fg="white", relief="flat", font=(FONT, 10, "bold"), padx=10)
        self.run_button.pack(fill="x", pady=(12, 4))
        self.status = _label(left, "Press Run day (takes a few seconds).", 9, MUTED,
                             justify="left", wraplength=190)
        self.status.pack(anchor="w")
        _label(left, "MAP KEY", 9, MUTED, mono=True).pack(anchor="w", pady=(16, 2))
        for color, text in [(VEHICLE_COLORS[i], f"V{i} trip") for i in range(5)] + [
                (RIVAL, "rival cells"), (ORANGE, "public-event area"), ("#e64a4a", "red tint = P(delay)"),
                (GREEN, "stop reached")]:
            row = tk.Frame(left, bg=PANEL)
            row.pack(anchor="w")
            tk.Frame(row, bg=color, width=14, height=10).pack(side="left", padx=(0, 6))
            _label(row, text, 8).pack(side="left")

        centre = tk.Frame(w, bg=BG)
        centre.grid(row=0, column=1, sticky="nsew", pady=10)
        self.title = _label(centre, "No day simulated yet", 11, bold=True, bg=BG)
        self.title.pack(anchor="w")
        # Slot controls sit above the map so they are always on screen.
        slider = tk.Frame(centre, bg=BG)
        slider.pack(fill="x", pady=(4, 2))
        tk.Button(slider, text="< Prev slot", command=lambda: self._step(-1), bg=PANEL, fg=INK,
                  relief="flat", font=(FONT, 9, "bold"), padx=8).pack(side="left")
        tk.Scale(slider, from_=0, to=11, orient="horizontal", variable=self.slot, length=360,
                 command=lambda _: self._draw(), bg=BG, fg=INK, troughcolor=PANEL,
                 highlightthickness=0, showvalue=True, label="Time slot (0-11)").pack(side="left", padx=8)
        tk.Button(slider, text="Next slot >", command=lambda: self._step(1), bg=PANEL, fg=INK,
                  relief="flat", font=(FONT, 9, "bold"), padx=8).pack(side="left")
        self.canvas = tk.Canvas(centre, width=28 * CELL + 30, height=28 * CELL + 30,
                                bg="#1b1430", highlightthickness=0)
        self.canvas.pack(anchor="w", pady=4)

        right = tk.Frame(w, bg=PANEL, padx=12, pady=10)
        right.grid(row=0, column=2, sticky="nsew", padx=(6, 10), pady=10)
        self.summary = _label(right, "", 10, justify="left", anchor="w", wraplength=430)
        self.summary.pack(anchor="w", fill="x")
        _label(right, "STOPS (parcels today)", 9, MUTED, mono=True).pack(anchor="w", pady=(10, 2))
        self.stops_table = self._table(right, ("Stop", "Parcels", "Hazmat", "Cold", "On time"),
                                       (60, 70, 70, 60, 80), 5)
        _label(right, "TRIPS IN THIS SLOT", 9, MUTED, mono=True).pack(anchor="w", pady=(10, 2))
        self.trips_table = self._table(right, ("Vehicle", "Stops", "Parcels", "Result"),
                                       (70, 110, 70, 150), 6)
        self.event_text = _label(right, "", 10, ORANGE, justify="left", anchor="w", wraplength=430)
        self.event_text.pack(anchor="w", fill="x", pady=(10, 0))
        _label(w, team_stamp(), 9, MUTED, mono=True, bg=BG).grid(row=1, column=0, columnspan=3,
                                                                pady=(0, 8))

    def _table(self, parent, columns, widths, height):
        table = ttk.Treeview(parent, columns=columns, show="headings", height=height)
        for column, width in zip(columns, widths):
            table.heading(column, text=column)
            table.column(column, width=width, anchor="w")
        table.pack(anchor="w", fill="x")
        return table

    # ---------------------------------------------------------- simulate
    def _run(self):
        try:
            seed = int(self.seed_var.get())
        except ValueError:
            self.status.configure(text="Day seed must be a whole number.", fg=RIVAL)
            return
        config, rival = self.config_var.get(), bool(self.rival_var.get())
        self.run_button.configure(state="disabled")
        self.status.configure(text=f"Simulating {config} day {seed}…", fg=MUTED)

        def worker():
            try:
                from src.project_control import run_day
                tower = _tower(rival)
                self.results.put((run_day(config, seed, tower), tower, None))
            except Exception as error:          # shown in the window
                self.results.put((None, None, error))

        Thread(target=worker, daemon=True).start()
        self._poll()

    def _poll(self):
        try:
            day, tower, error = self.results.get_nowait()
        except queue.Empty:
            self.window.after(200, self._poll)
            return
        self.run_button.configure(state="normal")
        if error is not None:
            self.status.configure(text=f"Run failed: {error}", fg=RIVAL)
            return
        self.day, self.tower = day, tower
        self.status.configure(text="Done. Move the slot slider.", fg=GREEN)
        first = min((trip["slot"] for trip in day["trip_log"]), default=0)
        self.slot.set(first)
        self._draw()

    def _step(self, delta):
        self.slot.set(max(0, min(11, self.slot.get() + delta)))
        self._draw()

    # --------------------------------------------------------------- draw
    def _draw(self):
        from src.risk_map import AREAS, cell_delay_probabilities
        from src.world import load_instance

        c = self.canvas
        c.delete("all")
        instance, grid, _ = load_instance()
        off = 24
        rows, cols = grid.shape
        for col in range(cols):
            c.create_text(off + col * CELL + CELL / 2, 10, text=str(col), fill=MUTED, font=(MONO, 7))
        for row in range(rows):
            c.create_text(10, off + row * CELL + CELL / 2, text=str(row), fill=MUTED, font=(MONO, 7))
        probabilities = None
        day = self.day
        if day is not None and self.risk_var.get():
            conditions = {"weather": day["weather"], "rush_hour": day["rush_hour"],
                          "vehicle_issue": day["vehicle_issue"], "event_area": day["event_area"] or None}
            probabilities = cell_delay_probabilities(self.tower.model, grid.shape,
                                                     self.tower.evidence(conditions),
                                                     conditions["event_area"])
        for row in range(rows):
            for col in range(cols):
                color = TERRAIN[int(grid[row, col])]
                if probabilities is not None and grid[row, col] >= 0:
                    color = _blend(color, 0.55 * float(probabilities[row, col]))
                x, y = off + col * CELL, off + row * CELL
                c.create_rectangle(x, y, x + CELL, y + CELL, fill=color, outline="#2a2040")
        centre = lambda cell: (off + cell[1] * CELL + CELL / 2, off + cell[0] * CELL + CELL / 2)
        if day is not None and day["event_area"]:
            r0, r1, c0, c1 = AREAS[day["event_area"]]
            c.create_rectangle(off + c0 * CELL, off + r0 * CELL, off + (c1 + 1) * CELL,
                               off + (r1 + 1) * CELL, outline=ORANGE, width=3, dash=(6, 3))
        # Trips of the selected slot.
        trips = [] if day is None else [t for t in day["trip_log"] if t["slot"] == self.slot.get()]
        reached = set()
        for trip in trips:
            color = VEHICLE_COLORS[int(trip["vehicle_id"][1:]) % len(VEHICLE_COLORS)]
            points = [coordinate for cell in trip["path"] for coordinate in centre(cell)]
            if len(points) >= 4:
                c.create_line(*points, fill=color, width=3)
            rival = [coordinate for cell in trip.get("rival_path", []) for coordinate in centre(cell)]
            if len(rival) >= 4:
                c.create_line(*rival, fill=RIVAL, width=2, dash=(3, 2))
            if trip.get("rival_path"):
                x, y = centre(trip["rival_path"][-1])
                c.create_polygon(x, y - 7, x - 6, y + 5, x + 6, y + 5, fill=RIVAL)
            reached |= set(trip.get("delivered_stops", []))
        # Depot and stops with today's parcel counts.
        x, y = centre(instance["start"])
        c.create_text(x, y, text="★", fill="#ffffff", font=(FONT, 15, "bold"))
        counts = Counter(p["stop"] for p in day["parcels"]) if day else Counter()
        for number, stop in enumerate(instance["delivery_stops"], start=1):
            x, y = centre(stop)
            ring = GREEN if number in reached else "#ffffff"
            c.create_oval(x - 9, y - 9, x + 9, y + 9, fill="#1b1430", outline=ring, width=3)
            c.create_text(x, y, text=f"S{number}", fill=INK, font=(FONT, 7, "bold"))
            if counts:
                c.create_text(x + 12, y - 12, text=str(counts[number]), fill="#ffe08a",
                              font=(FONT, 8, "bold"), anchor="w")
        self._fill_panels(trips)

    def _fill_panels(self, trips):
        for table in (self.stops_table, self.trips_table):
            table.delete(*table.get_children())
        day = self.day
        if day is None:
            self.summary.configure(text="Run a day to see the schedule, trips, risk and rival.")
            self.event_text.configure(text="")
            return
        self.title.configure(text=f"{day['configuration']} · day {day['day']} · slot {self.slot.get()} "
                                  f"of 0-11")
        conditions = ", ".join(text for flag, text in (
            (day["weather"], "rain"), (day["rush_hour"], "rush hour"),
            (day["vehicle_issue"], "sensor outage"),
            (day["event_area"], f"public event in the {day['event_area']}")) if flag) or "clear day"
        self.summary.configure(text=(
            f"Conditions: {conditions}\n"
            f"On time: {day['parcels_on_time']}/{day['parcels_total']} parcels   ·   "
            f"cost {day['route_cost']:.0f}   ·   interceptions {day['rival_interceptions']}\n"
            f"Trips {day['trips']}   ·   reschedules {day['reschedules']} (+{day['repairs']} after "
            f"failed trips)   ·   rules broken {day['constraint_violations']}"))
        by_stop = {}
        for parcel in day["parcels"]:
            row = by_stop.setdefault(parcel["stop"], Counter())
            row["all"] += 1
            row[parcel["class"]] += 1
            slot = parcel["delivered_slot"]
            row["on_time"] += int(slot is not None and parcel["window"][0] <= slot <= parcel["window"][1])
        for stop in sorted(by_stop):
            row = by_stop[stop]
            self.stops_table.insert("", "end", values=(f"S{stop}", row["all"], row["hazmat"],
                                                       row["cold_chain"], f"{row['on_time']}/{row['all']}"))
        for trip in trips:
            result = "all reached" if trip["status"] == "win" else trip["reason"].replace("_", " ")
            self.trips_table.insert("", "end", values=(
                trip["vehicle_id"], ", ".join(f"S{s}" for s in trip["stops"]), trip["parcels"], result))
        if not trips:
            self.trips_table.insert("", "end", values=("-", "no trip leaves", "", ""))
        event = next((e for e in day["disruptions"] if e["slot"] == self.slot.get()), None)
        if event:
            outcome = {True: "reschedule OK", False: "reschedule partial", None: "C0: no rescheduling"}
            self.event_text.configure(text=(
                f"Disruption at slot {event['slot']}: {event['event'].replace('_', ' ')} "
                f"(target {event['target']}) · {event['pending_parcels']} parcels pending · "
                f"{outcome[event.get('reschedule_success')]}"))
        else:
            self.event_text.configure(text="")


def open_fleet_day(master):
    return FleetDayWindow(master)
