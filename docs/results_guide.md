# Where the rival results come from

Abeera Farhan (458060) | Maryam Fatima (486678) | Syeda Hania Batool (462945)

The simulator reads the instructor-generated instance ba0a4959. It uses the
same 28 × 28 city and the same five stops for every full-city scenario.
The scenario generator derives a seed from the sorted CMS IDs and a scenario
index. It uses that seed to pick a reachable depot, toll budget, and starting
parcel health. A separate seeded stream picks the interceptor's initial cell.

At the benchmark's 22% slip setting, each attempted move keeps its direction
with probability 0.78 or tries one of the other three directions with
probability 0.22/3 each. A blocked redirect leaves the robot in place. Every
slip triggers a replan. The interceptor moves every second robot turn toward
a waypoint on the provisional route. The tests compare each policy on the
same seeds and initial states, with a limit of 180 robot turns. Policies may
make different moves and waits, so the realized sequence of slips can differ.

Each row in the results CSV records a simulator run. A win means all five
deliveries finished with the robot surviving. Interception or parcel breakage
is a loss. A step limit or unresolved planning result is a draw. The
original report's 13 wins, 4 draws and 13 losses are from the one-turn policy
on the 30 scenarios starting at index 0. The GUI labels any newer saved cohort
with its batch index. Its current run uses your controls and is shown separately.

The newer experiment compares one- and two-turn slip forecasts, proactive
route detours, and detours used only after the robot repeatedly revisits the
same area. Detours affect the planner's preference for cells but carry no
extra charge in the real simulation. It only uses the rival's observed
position, without exposing hidden terrain to the route planner.

Run the comparisons from the project root:

```powershell
.\.venv\Scripts\python.exe -m src.policy_experiment --start 3000 --count 30 --policies one_turn two_turn detour combined
.\.venv\Scripts\python.exe -m src.policy_experiment --start 4000 --count 30 --policies one_turn two_turn escape
.\.venv\Scripts\python.exe -m src.policy_experiment --start 3000 --count 30 --policies escape --tag supplementary
.\.venv\Scripts\python.exe -m src.policy_experiment --start 4000 --count 30 --policies detour combined --tag supplementary
.\.venv\Scripts\python.exe -m src.policy_experiment --combine
```

The experiment saves per-run CSVs in `results/tables` and Wilson 95% intervals
and paired win-rate differences in `results/logs`. These numbers describe
the simulated city and benchmark settings. The supplied design reference is
used for the dashboard styling.

The combined overview compares all five policies on the same 60 new
scenarios. The dashboard initially selects the policy with the most wins in
that overview, using fewer losses to break ties. This ranking describes the
tested scenarios. The original written report retains its one-turn baseline.
