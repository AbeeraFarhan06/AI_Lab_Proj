# Autonomous Delivery OEL

Abeera Farhan (458060) | Maryam Fatima (486678) | Syeda Hania Batool (462945)

Instance `ba0a4959` is a 28 by 28 city with five stops, an interceptor, and an assigned slip probability of 0.22. The project includes Parts A to E, experiment reproduction, the simulator-trained Bayesian risk model, a local LLM dispatcher for four project tools, and the integrated desktop UI.

## Run the demo

Open PowerShell in the project folder. The existing Python 3.14 virtual environment has the listed dependencies. For a fresh environment, install them with `python -m pip install -r requirements.txt`. The desktop demo uses Tkinter from standard Windows Python.

```powershell
.\.venv\Scripts\python.exe -m src.ui
.\.venv\Scripts\python.exe -m src.demo --slip 0.5 --stop 2 1 15 --seed 7 --steps 80
.\.venv\Scripts\python.exe -m pytest -q
```

The UI has an algorithm selector, slip setting, stop override, twist switches, and replay. Purple shows the initial provisional route. Teal shows the actual path. The red diamond marks the interceptor. Green stop markers indicate delivered parcels. The CLI saves a stamped replay to `results/logs/live_demo.json`.

Select **Ask Delivery AI** in the right panel to request route planning,
simulation, schedule generation, or an exact Bayesian risk estimate. It uses
the local Ollama model `qwen3:4b`; keep the Ollama service running. Model
requests run asynchronously so the map remains responsive.

The base city comes from the instructor's `instance.json` and `grid_ba0a4959.npy`. `config/demo_rules.json` holds editable assumptions for fog, tolls, protection, slipping, and the rival. See [rule decisions](assumptions.md). The demo defaults are group choices. Obtain any approval record required for the third twist.

**Max states** and **Search time (s)** set the limits for each planning attempt in the dashboard. The CLI accepts the same settings through `--planning-max-expansions` and `--planning-max-seconds`.

Under **Twists**, select the parcel beside **Fragile** and run the simulation again. P2 is the default. On the command line, use `--fragile-stop-id 3` to make P3 fragile for that run.

Click **Compare planners** under the map to test all seven route planners in one table. The table uses the current map, stops, twists and search limits. It reports the initial planning time, states expanded, route cost and outcome for each available heuristic combination.

## Reproduce the baseline experiments and report

```powershell
.\.venv\Scripts\python.exe run_all.py
.\.venv\Scripts\python.exe run_all.py --reuse-results
```

The first command trains the 2,000-episode Bayesian model, evaluates the 20 dispatcher prompts, runs the OEL benchmark and 30-scenario experiment groups, then runs the semester-project comparisons and builds both reports. Keep the local Ollama service running for the dispatcher evaluation. It writes raw CSV tables to `results/tables`, seeded scenarios and interval summaries to `results/logs`, figures to `results/figures`, and PDFs to `output/pdf`. Allow several minutes. The second command redraws both reports using saved measurements.

The same `run_all.py` command also runs the semester-project C0/C1/C2 comparison for 10 seeded days and builds `output/pdf/semester_project_report.pdf`. The project runner saves daily measurements in `results/tables/project_daily_trials.csv`, scheduling comparisons in `results/tables/project_scheduling_trials.csv`, and aggregate metrics in `results/experiments/project_comparison.json`. Refresh only the project measurements with `python -m src.project_control --days 10`; rebuild its PDF with `python -m src.project_report`.

The Tkinter control tower includes a **Fleet / Risk Snapshot** and **Project control details** view alongside the map, planned and travelled routes, interceptor, and dispatcher. Use **Enable rival in project run** and **Run 10-day project comparison** to regenerate the project metrics with or without the rival. Mode-specific results are retained in `results/experiments/project_comparison_rival_on.json` or `project_comparison_rival_off.json`. The CLI supports the same choice with `python -m src.project_control --days 10 --rival` or `--no-rival`. The OEL route replay has its own **Interceptor** switch.

Study settings include 30 crops shared across all search configurations, the original five-stop city, 30 scenarios per weight profile and pruning setting, and 30 paired full-city episodes per slip probability. Costs are summarized over successful routes when discussing completion. Raw trials retain failures and resource cutoffs. Time and memory vary by machine.

The simulator now checks possible slip directions when the rival is visible.
The comparison holds the interceptor, weights, movement rules and seeds fixed
and toggles only this check. The main game summary contains the comparison on
the original 30 scenarios. A separate tactical policy validation uses 30 fresh
seeds. Use the CLI's `--no-slip-aware-tactics` switch to replay the older
decision policy, or regenerate the fresh validation with
`python -m src.experiments --section tactical`.

The optional two-turn forecast scores what the robot can do after each possible
first move, including redirects. It keeps the same fog, slip rate and
interceptor. The main report uses the default one-turn policy. To try the
two-turn policy or reproduce its separate paired comparison:

```powershell
.\.venv\Scripts\python.exe -m src.demo --slip 0.22 --seed 8 --tactical-horizon 2
.\.venv\Scripts\python.exe -m src.horizon_experiment --workers 1
```

The comparison saves its summaries and per-seed results separately under
`results/logs/tactical_horizon_2000_30.json` and `results/tables/tactical_horizon_2000_30.csv`.

## Train and inspect the Bayesian risk model

```powershell
.\.venv\Scripts\python.exe -m src.bayesian_network
```

This runs 2,000 seeded delivery-simulator episodes, learns smoothed binary
CPTs for weather, rush hour, congestion, the two configured risk causes, and
delivery delay, then runs exact pgmpy queries and handwritten rejection
sampling at 1,000 and 100,000 samples. Outputs are saved to
`results/data/bayesian_observations.csv`, `results/data/bayesian_cpt.json`,
`results/experiments/bayesian_inference.json`, and
`results/figures/bayesian_network.png`. Scenario rates and the delay threshold
are reproducible modeling assumptions recorded in the CPT and evaluation
files; they are not measured city statistics.

## Use and evaluate the LLM dispatcher

The desktop UI's **Ask Delivery AI** action exposes `plan_route`, `simulate`,
`reschedule`, and `query_risk`. Requests are converted to a structured JSON
function call, validated against the tool's argument rules, and executed by the
existing project modules.

```powershell
.\.venv\Scripts\python.exe -m src.llm.run_evaluation
```

The seeded live evaluation covers twenty project-aligned prompts and saves
per-case tool choice, arguments, execution status, result consistency, and
latency to `results/experiments/llm_project_evaluation.json`. The runner saves
after each case and resumes incomplete or failed cases.



The Autonomous Delivery Lab desktop dashboard also exposes the route-detour policies.
See the [results guide](docs/results_guide.md) for the difference between a
saved benchmark batch and a single replay, and for the commands to reproduce
the comparisons.

## Backend and viva

| Module | Purpose |
| --- | --- |
| `world.py`, `visualize.py` | Validate the instructor data, benchmark cost maps, and draw the stamped city |
| `state.py`, `twists.py`, `delivery.py` | Hashable resource-aware state and legal transitions |
| `observation.py` | Sense the true grid and create an optimistic planning problem from observations |
| `search.py`, `heuristics.py` | From-scratch BFS, UCS, DLS, IDS, Greedy, A*, Weighted A*, and heuristic bounds |
| `game_search.py`, `rival.py` | Deterministic Minimax, Alpha-Beta, and the interceptor model |
| `bayesian_network.py` | Simulator-trained risk CPTs, pgmpy exact inference, and handwritten rejection sampling |
| `simulator.py`, `demo.py`, `ui.py` | Seeded execution, replanning, and live controls |
| `experiments.py`, `report.py` | Trial manifests, comparisons, intervals, charts, and the PDF |
| `llm/dispatcher.py`, `llm/tools.py` | Local Qwen function selection, argument validation, and project tool execution |

The shared entry points are `DeliveryProblem`, `plan_route(problem, initial_state=None, algorithm="astar")`, and `simulate_episode(problem, rules, seed)`. The route planner's objective is terrain entry cost plus careful-movement cost. A separate toll balance constrains feasible moves. Marked failures and limits never count as delivered.

Read the [heuristic proof](docs/heuristic_proof.md) and [viva walkthrough](docs/viva.md) before the presentation. The report covers PEAS, why a reflex policy fails, comparisons, confidence intervals, ablation, failure analysis, and ethics.
"# AI_Lab_Proj" 
"# AI_Lab_Proj" 
