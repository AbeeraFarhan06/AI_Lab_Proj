# Live demonstration and viva

Abeera Farhan (458060) | Maryam Fatima (486678) | Syeda Hania Batool (462945)

1. Run `python -m src.ui`, select A*, and choose Plan and simulate. Use the slider to show how the provisional plan differs from the actual trajectory. Purple marks the initial route, teal the executed path, and red the interceptor. Green stop markers indicate deliveries at the selected replay step.
2. Set slip probability to `0.5` and rerun with the same seed. The probability applies to each attempted movement, while waiting draws no slip. Show the realized count and the matching number of replans. For a controlled comparison use the paired rows in `results/tables/slip_pairs.csv`, including unsuccessful runs.
3. Enter `2, 1, 15` to move P2 from `(1,16)` to `(1,15)`, or toggle the fragile twist. The loader checks bounds, obstacles and duplicate stops and recomputes the planning problem. To demonstrate identical settings from PowerShell:

   ```powershell
   .\.venv\Scripts\python.exe -m src.demo --algorithm astar --slip 0.5 --stop 2 1 15 --seed 7 --steps 80
   ```

4. Open the stamped log in `results/logs/live_demo.json` for the case result. The UI and CLI share `run_demo` and reuse the same deterministic transitions and seeded simulator. The command accepts `--no-fog`, `--no-tolls`, `--no-fragile`, and `--no-rival`. Any override stays in that run.

For a verified side-by-side replay on the original depot and stops, use seed 8
and slip probability 0.22. The earlier tactics were intercepted after four
deliveries. With slip-aware tactics, the robot delivered all five parcels.
Both commands use the same interceptor configuration.

```powershell
.\.venv\Scripts\python.exe -m src.demo --slip 0.22 --seed 8 --no-slip-aware-tactics
.\.venv\Scripts\python.exe -m src.demo --slip 0.22 --seed 8
```

Each member should be able to explain:

- **World and resources.** A traversable move costs the destination terrain. Toll fees spend the budget separately. With fragile mode active, ordinary rough entry damages the parcel before a possible delivery. Health zero is a terminal loss, and careful movement pays a separate cost to preserve health.
- **Search.** BFS minimizes action count in the unconstrained-cost setting. UCS minimizes cumulative cost. DLS stores only the current path. IDS restarts DLS at increasing limits. Greedy prioritizes the estimate. A* combines cost so far and an admissible estimate. Weighted A* trades away its optimality guarantee. Read the paths and outcomes recorded for the suboptimal weighted example.
- **Heuristic.** Explain the relaxed cost field, the stop order recurrence, why each destination premium is paid once, and how the rough-entry floor forces careful moves. Distinguish mathematical admissibility, consistency on one map, and statistical evidence.
- **Fog.** Unknown cells are represented explicitly. Belief-based planning uses a temporary optimistic map. Passing a fog planner the true grid would make the result unfair. Discovery of a changed planned cell triggers replanning.
- **Rival.** MAX uses a reduced local game when the rival is visible. MIN models opposition. Pruning cannot change the game value. Move ordering changes how often bounds cut off child branches. The executing interceptor pursues a future waypoint using its own BFS. The game model assumes deterministic moves, while the simulator may move the robot elsewhere.
- **Slip-aware tactics.** With a visible rival, score the intended action,
  its three possible redirects, and waiting. Evaluate capture before and after
  the scheduled rival reply using the belief map. This can choose a detour or
  wait rather than repeatedly exposing the robot to the same adjacent cell.
  The live CLI accepts `--no-slip-aware-tactics` to compare with the old policy.
- **Outcomes.** A win delivers every parcel, a loss comes from interception or breakage, and an unresolved planning or step limit is a draw. Lower raw cost can indicate early failure. Interpret paired completion cost only on pairs that both succeeded, and report the pair count.
- **Instance.** All project settings come from `oel_instance.py --project` (fleet 5, capacity 6, capabilities per vehicle, 57/147 parcels, 12 slots, public_event and sensor_outage, λ 1.91, disruptions at slots 3, 5, 9). Know the design choices we added and why: 3 depot departures per slot (1 would make 147 parcels infeasible: 1 × 12 × 6 = 72), slot budget 150, toll budget 32.
- **CSP.** Variables, domains and rules (a)–(f); MRV picks the parcel with the fewest legal values; forward checking removes values that became illegal after an assignment and backtracks when a domain is empty; min-conflicts moves a conflicted parcel to its least-conflicting value. Explain why random-start min-conflicts stalls on the toll and depot rules.
- **Bayesian network.** The graph, counting CPTs from 2,000 runs, why the rival is off in training (delay = lateness), exact inference vs rejection sampling (accepted samples), and both explaining-away examples. Risk cost c × (1 + λ × P(delay | cell)) with the event area as per-cell evidence.
- **Control tower.** The 12-slot loop, what each disruption does, why C0 breaks rules and is intercepted more (long multi-stop trips), and how on-time is measured.
- **Dispatcher.** The LLM (local Qwen 3 4B) returns one tool and its arguments as JSON. Python validates them before anything runs (a rejected call goes back to the LLM once with the error), removes values the request never stated, logs a second opinion from rules, and writes the answer from the tool's own numbers. `python -m src.llm.run_evaluation` runs the ten test requests and records every wrong tool and invented value in `results/experiments/llm_project_evaluation.json`.
