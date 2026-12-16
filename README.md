# Smart City Delivery Control Tower (CS-370 Semester Project)

Abeera Farhan (458060) | Maryam Fatima (486678) | Syeda Hania Batool (462945)

Our OEL delivery robot's city (instance `ba0a4959`, a 28 × 28 grid with five
stops) becomes a small delivery company. All project settings come from the
instructor's generator: `python oel_instance.py --project 458060 486678 462945`
(5 vehicles of capacity 6 with given capabilities, 57 parcels a day, a
147-parcel stress test, 12 slots, causes public_event and sensor_outage,
λ = 1.91, disruptions at slots 3, 5 and 9). `python -m src.project_instance`
copies them into `config/project_settings.json`. The system:

1. **Rival agent (Task 1):** competes with an *interceptor* rival using our own
   Minimax and Alpha-Beta search in a 7 × 7 window with our own evaluation
   function, while the vehicle slips with probability 0.22 and replans after
   every slip.
2. **Fleet scheduling (Task 2):** assigns each of the 57 daily parcels to a
   vehicle and a time slot as a CSP with rules (a)–(f) (rule (f) is the toll
   budget from our toll_gates_budget twist), using backtracking with MRV and
   forward checking, and min-conflicts for the 147-parcel stress test.
3. **Delivery risk (Task 3):** learns a Bayesian network (weather, rush hour,
   congestion, public_event, sensor_outage, delay) from 2,000 simulator runs,
   answers exact queries with pgmpy (including explaining away), checks them
   with our own rejection sampling, and turns P(delay) into risk-aware road
   costs c × (1 + λ × P(delay | cell)).
4. **Integrated control tower (Task 4):** a 12-slot daily loop (schedule →
   route → drive with slips and the rival → reschedule at each disruption),
   an LLM dispatcher with four tools, and a C0/C1/C2 comparison over 10 days
   with 95% confidence intervals.

Every algorithm (BFS, UCS, IDS, DLS, Greedy, A*, Weighted A*, Minimax,
Alpha-Beta, backtracking, forward checking, min-conflicts, rejection sampling)
is written from scratch in `src/`. pgmpy is used only to build the network and
for exact inference, as the brief allows.

## Setup (once)

Open PowerShell in this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**LLM dispatcher:** install [Ollama](https://ollama.com/download), then pull the
model once:

```powershell
ollama pull qwen3:4b
```

Keep Ollama running during the demo. If Ollama is not reachable, the
dispatcher still works using an offline rule-based parser, and every answer is
labelled `[Offline rule-based mode: Ollama not reachable]`. Use the real LLM for
the graded demonstration.

## Run

| What | Command |
| --- | --- |
| Dashboard (the demo) | `.\.venv\Scripts\python.exe -m src.ui` |
| Reproduce **all** results, figures, both PDF reports and the Word report's dispatcher part (keep Ollama running) | `.\.venv\Scripts\python.exe run_all.py` |
| Redraw reports from saved results only | `.\.venv\Scripts\python.exe run_all.py --reuse-results` |
| Tests | `.\.venv\Scripts\python.exe -m pytest -q` |

`run_all.py` takes several minutes. It writes tables to `results/tables`,
logs to `results/logs`, figures to `results/figures`, experiment summaries to
`results/experiments`, and reports to `output/pdf`.

### Individual parts

| Part | Command |
| --- | --- |
| Project settings from `oel_instance.py --project` | `python -m src.project_instance` |
| OEL `plan(start, goals)` / `cost(a, b)` | `python -m src.oel_api` |
| Task 1 experiments (pruning depths 1–5, 30 games, slips) | `python -m src.experiments --section rival` |
| Task 2 schedule printout | `python -m src.city_scheduler` |
| Task 3 network, queries, sampling | `python -m src.bayesian_network` |
| Task 4 C0/C1/C2 over 10 days | `python -m src.project_control --days 10` (`--no-rival` to disable the rival) |
| Task 4 dispatcher test (10 requests, needs Ollama) | `python -m src.llm.run_evaluation` |
| Project report PDF | `python -m src.project_report` |
| One replay on the command line | `python -m src.demo --slip 0.22 --seed 8` |

(Prefix each with `.\.venv\Scripts\` as above.)

## Demo script (Lab 15)

1. **Normal day.** Start the dashboard. Pick **A\***, press **Plan and run
   route**, then **Play**. Purple dashed = initial plan, cyan = travelled path,
   pink triangle = interceptor, green stops = delivered. The metric bar shows
   cost, nodes, tolls, fragile-parcel health and slip replans.
2. **Day with disruptions.** Press **Project control details**. It shows
   C0/C1/C2 outcomes, the latest parcel schedule (vehicle × slot) with its
   constraint check, the risk-route change, and each disruption
   (power outage, weather change, vehicle breakdown) with its reschedule.
   **Run 10-day project comparison** regenerates these numbers live.
3. **Fleet day.** Press **Fleet day view (map, trips, risk)**, choose C0/C1/C2
   and press **Run day**. Move the slot slider (0–11): the map shows every
   vehicle's trip in that slot, the rival's cells, the public-event area and
   the risk of each cell (red tint); the side panel lists the parcels per stop
   (S1–S5 are the five OEL addresses; the 57 parcels go to them) and the
   disruption of the slot. Slot 3 shows the rival swarm, slot 5 the depot
   outage, slot 9 the V0 breakdown.
4. **Dispatcher request.** Press **Ask Delivery AI** and type, for example:
   - `Deliver stop 3 first` (plan_route)
   - `Is the east corridor risky now?` (query_risk with an area)
   - `What is the probability of a delay on a rainy rush-hour day?`
   - `How likely is a sensor outage given a delay and congestion?` (explaining away)
   - `Vehicle 0 broke down at slot 9, fix the rest of today's schedule` (reschedule)
   - `Run today's deliveries` (simulate one control-tower day)

   The window shows the tool the LLM chose, the arguments **after** the
   checks, the validation result and the tool's answer. Values the LLM
   produced but the request never stated are removed before the tool runs and
   listed under the answer; if the LLM's first tool call was rejected, that is
   shown too.

### The four dispatcher tools

| Tool | What it does | Arguments |
| --- | --- | --- |
| `plan_route` | A* route from the depot through chosen stops, risk-aware by default | stops, first_stop, risk_aware, event_area, weather, rush_hour |
| `simulate` | runs whole control-tower days (Task 4 loop) | configuration C0/C1/C2, days, seed, rival |
| `reschedule` | CSP schedule of today's parcels, optionally after a disruption | algorithm, event, slot, vehicle, seed, max_steps |
| `query_risk` | exact Bayesian query; with an area, its risk with and without a public event | variable, evidence, area |

**Changing a parameter at the viva:** edit the value in
`config/project_settings.json` (for example `vehicle_capacity`,
`parcels_per_day`, `time_slots`, `risk_factor`, a disruption `slot`), then run
`python -m src.project_control --days 10` or press **Run 10-day project
comparison**. If you change `additional_causes`, run
`python -m src.bayesian_network` first to retrain the network. To regenerate
everything from the instance, run `python -m src.project_instance`. For
OEL-level settings (slip, rival depth, fog radius, tolls) edit
`config/demo_rules.json` or use the dashboard fields.

## Where each requirement is

| Brief | Implementation | Results |
| --- | --- | --- |
| `plan(start, goals)`, `cost(a, b)` | `src/oel_api.py` (wraps `src/search.py`) | used by the CSP travel check |
| T1 game window, Minimax, Alpha-Beta | `src/rival.py` (7 × 7 window, radius 3), `src/game_search.py` | `results/tables/pruning_trials.csv` (nodes per depth) |
| T1 evaluation function, 7 features, weight tuning | `ReducedGame.features` in `src/rival.py` | `results/tables/evaluation_weights.csv` |
| T1 slips and replanning, 30 games with Wilson 95% CIs | `src/simulator.py`, `src/experiments.py` | `results/logs/game_summary.json` |
| T2 constraints (a)–(f) | `src/scheduling.py` (rule (f) = toll budget), instance fleet in `src/city_scheduler.py` | `python -m src.city_scheduler` |
| T2 backtracking + MRV + forward checking, min-conflicts | `solve_backtracking`, `solve_min_conflicts` in `src/scheduling.py` | `results/tables/project_scheduling_trials.csv` |
| T3 network, CPTs by counting, exact queries, explaining away | `src/bayesian_network.py` | `results/data/bayesian_cpt.json`, `results/figures/bayesian_network.png`, `results/experiments/bayesian_inference.json` |
| T3 rejection sampling (1,000 and 100,000) | `rejection_sampling` in `src/bayesian_network.py` | same file |
| T3 risk-aware costs, route change | `src/risk_map.py` | `risk_route_comparison` in `results/experiments/project_comparison.json` |
| T4 daily loop with disruptions and rescheduling | `run_day` in `src/project_control.py` | `results/tables/project_daily_trials.csv` |
| T4 LLM dispatcher, 4 tools, argument validation | `src/llm/dispatcher.py`, `src/llm/tools.py` | `results/experiments/llm_project_evaluation.json` |
| T4 C0/C1/C2 with 95% CIs | `run_project` in `src/project_control.py` | `results/experiments/project_comparison.json`, `output/pdf/semester_project_report.pdf` |
| Dashboard | `src/ui.py` (Tkinter) | |
| Team stamp on outputs | `src/branding.py` (instructor `stamp()`) | every table, figure, log, UI screen, PDF page |

## How the C0/C1/C2 metrics are defined

- **C0** (OEL planner only): no CSP. Each slot, each free vehicle loads the
  first ready parcels it can carry, first come first served. **C1** adds the
  CSP schedule and rescheduling at every disruption. **C2** adds risk-aware
  costs. All three see the same parcels, day conditions and trip seeds.
- **On-time delivery rate** (main metric): a parcel counts when its stop is
  reached inside its time window. The slot of a delivery is the trip's start
  slot plus floor(steps / 80).
- **Route cost:** the real terrain cost of the cells driven. In C2 the risk
  multiplier steers the planner but is not counted as travel cost.
- **Rival interceptions:** trips that ended with the rival catching the vehicle.
- **Rules broken:** CSP rules broken by what was loaded (C0) or by the CSP
  schedule (C1/C2, 0 when the solver succeeds).
- If a reschedule is infeasible, the most constrained parcels are deferred
  and the rest are still scheduled.

## Assumptions

The instance values come from `oel_instance.py --project`. Our generated
parcels, depot departures per slot, slot travel budget, toll budget, day
conditions and cause effects are design assumptions, documented in
[assumptions.md](assumptions.md) and in each module's docstring.

See [docs/viva.md](docs/viva.md), [docs/heuristic_proof.md](docs/heuristic_proof.md)
and [docs/results_guide.md](docs/results_guide.md) for viva preparation.
