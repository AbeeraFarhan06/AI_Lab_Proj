# Rule decisions and implementation status

Abeera Farhan (458060) | Maryam Fatima (486678) | Syeda Hania Batool (462945)

## Confirmed inputs

- Base instance: `ba0a4959`, grid 28 x 28, start `(4, 3)`.
- Stops: P1 `(3, 0)`, P2 `(1, 16)`, P3 `(1, 11)`, P4 `(9, 9)`, P5 `(11, 5)`.
- Terrain costs: road 2, grass 6, mud 7, ford 9.
- Assigned twists: fog/partial observability and toll gates/budget.
- Rival: interceptor, assigned search depth 3; slip probability 0.22.
- The user has included Fragile Parcel as the third twist in project scope.
  The user approved demonstration parameters for all three twists. Instructor approval is tracked separately.

## Implemented baseline conventions

- Four-direction movement, no diagonals or wraparound; boundaries and blocked
  cells reject an action.
- Charge the destination terrain cost. Do not charge the initial depot cell.
- Deliver a parcel on arrival at its stop; visiting again does not duplicate it.
  If a configured stop is at the depot, it is already delivered initially.
- All stops must be delivered, in any order. No return to the depot is required.
- Toll money is a feasibility resource, separate from terrain/protection cost.
  This optimization objective is a documented project convention.
- The figure and movement demo show a full-information, deterministic baseline.
  They do not represent fog-limited planning or stochastic/rival gameplay.

## Toll mechanism and demo settings

The generator assigns the twist name but no gates, fees, or initial budget.
`TollRules` accepts explicit integer budget and gate fees. No gates are invented
for the base city; the baseline has no gates and a budget of zero.

Prototype convention: each entry onto a gate pays its fee, including repeated
entries. Starting on a gate does not pay a fee. An unaffordable entry is illegal.
The demo puts gates at (3, 3) and (5, 3), charging 3 and 2 from a budget of 12.
Those are the two legal first entries from the original depot. Configured
fees and budget are editable in the demonstration rule file. Tests cover
budget exhaustion and taking a detour around an unaffordable gate.

## Fragile mechanism and demo settings

The following user-approved settings apply to the demonstration.

| Parameter | Proposed value |
| --- | --- |
| Fragile destination | P2, the stop at `(1, 16)` |
| Starting health | 3 |
| Rough terrain | Mud and ford (codes 2 and 3) |
| Damage on a normal rough entry | 1 |
| Extra movement cost for careful mode | 3 |

The default demo passes these settings to the configurable fragile mechanism.
All five values can be changed without editing the transition code.

Prototype conventions to review together with those parameters:

- Damage occurs on entry, before delivery, including on the fragile destination.
- Careful mode prevents that entry's damage and adds its configured movement
  cost on every careful move. It does not reduce the toll balance separately.
- Health zero means terminal failure. The move still has a recorded cost and
  destination, but the broken parcel is never marked delivered.
- Once delivered intact, the parcel is no longer carried and cannot take further
  damage. Careful mode is then unavailable.

## Semester-project instance and design assumptions

The project settings come from the instructor's `oel_instance.py --project`
for our three CMS IDs (`python -m src.project_instance` writes
`config/project_settings.json`). From the instance: 5 vehicles, capacity 6,
the capabilities of each vehicle, special classes hazmat and cold_chain,
57 parcels per day, a 147-parcel stress test, 12 slots, windows of 4 slots,
1 charging bay, risk causes public_event and sensor_outage, lambda 1.91 and
the disruptions rival_swarm (slot 3, 3 extra rival moves), depot_outage
(slot 5, 1 slot) and vehicle_breakdown (slot 9, vehicle V0).

Our own design choices (the instance does not give them):

| Choice | Value | Why |
| --- | --- | --- |
| Depot departures per slot, rule (e) | 3 | With 1 (the charging bays) at most 1 x 12 x 6 = 72 parcels fit, so the 147-parcel stress test would be infeasible; ceil(147 / 72) = 3. |
| Slot travel budget, rule (d) | 150 OEL cost units | A trip's closed depot tour (OEL `cost(a, b)`) must fit one slot: up to about three nearby stops. |
| Toll budget per vehicle per day, rule (f) | 32 | From our toll_gates_budget twist: gates at (3, 3) fee 3 and (5, 3) fee 2 lie on the paths out of the depot. 32 is the smallest round value at which min-conflicts solves the stress test reliably while the rule still binds. |
| Parcels | 1 capacity unit each; 60% standard, 20% per special class; random stop; window start 0-8 | Reproducible from the CMS-ID seed. |
| Simulator steps per slot | 80 | A delivery reached after more steps falls in a later slot. |
| Day conditions | rain 0.25, rush hour 0.35, sensor outage 0.12, public event in one area 0.5 | Drawn per day; the same for C0, C1 and C2. |
| Areas | north, east, centre, south, west (rows/cols in `src/risk_map.py`) | Let the dispatcher answer "is the east corridor risky?". |

The fragile-parcel twist stays in the OEL simulator; the project CSP uses
the instance's classes (standard, hazmat, cold_chain).

## Bayesian network (Task 3)

- public_event raises P(congestion) by 0.40; sensor_outage switches fog on
  (2 cells) and adds 4 recalibration steps; rain adds 0.08 to the slip
  probability; congestion makes the vehicle wait with probability 0.20.
- Training runs have the rival off, so delay means lateness: a run is delayed
  when it needs more than ceil(1.5 x 47) + 12 = 83 steps (about the 90th
  percentile of clear, off-peak runs).
- Risk-aware cost of a cell: c x (1 + lambda x P(delay | day evidence, public
  event in this cell's area or not)), congestion unobserved.

## Fog, slips, and rival

- Fog reveals cells within Manhattan radius 2 at initialization and after each
  turn. The agent retains observations. Stop coordinates and toll schedules
  are public. Unknown cells in a provisional plan use optimistic terrain.
- A slip redirects an attempted cardinal move uniformly to one of the other
  three directions. The careful flag survives redirection. A blocked attempt
  stays in place and has zero cost in the demo. A wait skips the slip draw.
- A seeded rival starts at least 10 Manhattan cells from the depot when possible.
  It takes one adjacent move toward the third upcoming route position every
  second robot round. Period 1 is available as a stronger configuration. The
  robot acts first. Matching positions capture the robot. Finishing
  all deliveries wins, capture or breakage loses, and a resource or step limit
  records a draw and its reason.
- Robot tactics use a deterministic local game with a radius-3 square window and
  depth 3. The executing interceptor searches its true grid for a waypoint approach.
  Tactical scoring penalizes revisits among the previous 12 positions.
  The simulator selects careful mode when a slip onto adjacent rough terrain
  would exhaust the parcel's current health.
- With nonzero slip probability and a visible rival, the robot scores each
  candidate action over its intended direction and the three possible
  redirects. It estimates interception using the visible rival and predicts
  the rival's next waypoint move on the belief map. Each predicted capture has
  a utility penalty of 260, selected in an exploratory scenario batch before
  evaluating on a fresh seed range. Remaining route cost, separation,
  revisits and resource use rank the other outcomes. The estimated capture
  probability applies to that belief and one turn.
- Minimax and Alpha-Beta retain deterministic transitions. Set the execution
  option `slip_aware_tactics` to false for a comparison with the earlier
  policy under the identical interceptor move period, weights and seeds.
- Retain the instructor's approval record for the third twist alongside the
  submitted demonstration choices.
