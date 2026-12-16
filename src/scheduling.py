"""Fleet scheduling as a CSP, solved with our own algorithms.

Variables: one per parcel. Value: (vehicle_id, time_slot).

Constraints
(a) time window      earliest_slot <= slot <= latest_slot
(b) compatibility    the vehicle can carry the parcel's class
(c) capacity         parcels of one vehicle in one slot fit its capacity
(d) travel time      the closed depot tour of a vehicle in one slot costs at
                     most ``slot_travel_budget`` (OEL planner cost units), so
                     the vehicle can drive from one parcel to the next and is
                     back before its next slot
(e) depot            at most ``depot_capacity_per_slot`` vehicles leave the
                     depot in one slot (0 while the depot is closed)
(f) toll budget      (twist toll_gates_budget) the tolls a vehicle pays over
                     the day stay within ``toll_budget_per_vehicle``
plus an optional ``extra_constraint(problem, assignment)`` callback.

Solvers: ``solve_backtracking`` (MRV + forward checking) and
``solve_min_conflicts`` (local search). No third-party CSP solver is used.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from itertools import permutations
from time import perf_counter
from typing import Callable


DEPOT = "DEPOT"


@dataclass(frozen=True)
class Vehicle:
    vehicle_id: str
    capacity: float
    compatible_classes: frozenset[str]


@dataclass(frozen=True)
class Parcel:
    parcel_id: str
    parcel_class: str
    weight: float
    destination: str
    earliest_slot: int
    latest_slot: int


@dataclass
class SchedulingProblem:
    vehicles: tuple[Vehicle, ...]
    parcels: tuple[Parcel, ...]
    time_slots: int
    depot_capacity_per_slot: int
    # Directed cheapest-path costs keyed by (origin, destination); locations
    # are DEPOT or destination labels. Empty means travel is unconstrained.
    route_costs: dict[tuple[str, str], float] = field(default_factory=dict)
    max_route_cost: float = float("inf")
    slot_travel_budget: float = float("inf")
    extra_constraint: Callable | None = None
    # Toll paid on each directed segment, same keys as route_costs.
    segment_tolls: dict[tuple[str, str], float] = field(default_factory=dict)
    toll_budget_per_vehicle: float = float("inf")
    # Disruptions and rescheduling.
    first_slot: int = 0                                  # earliest usable slot
    depot_closed_slots: frozenset = frozenset()          # depot outage
    unavailable: frozenset = frozenset()                 # {(vehicle_id, slot)}
    _tours: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    # ----------------------------------------------------------- validation
    def validate(self):
        if not self.vehicles:
            raise ValueError("At least one vehicle is required.")
        if not self.parcels:
            raise ValueError("At least one parcel is required.")
        if self.time_slots < 1:
            raise ValueError("time_slots must be positive.")
        if self.depot_capacity_per_slot < 1:
            raise ValueError("depot_capacity_per_slot must be positive.")
        for name in ("max_route_cost", "slot_travel_budget", "toll_budget_per_vehicle"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or math.isnan(value) or value < 0:
                raise ValueError(f"{name} must be non-negative.")
        vehicle_ids = [v.vehicle_id for v in self.vehicles]
        parcel_ids = [p.parcel_id for p in self.parcels]
        if len(vehicle_ids) != len(set(vehicle_ids)):
            raise ValueError("Vehicle IDs must be unique.")
        if len(parcel_ids) != len(set(parcel_ids)):
            raise ValueError("Parcel IDs must be unique.")
        for vehicle in self.vehicles:
            if not math.isfinite(vehicle.capacity) or vehicle.capacity <= 0:
                raise ValueError("Vehicle capacity must be positive and finite.")
        for parcel in self.parcels:
            if not math.isfinite(parcel.weight) or parcel.weight <= 0:
                raise ValueError("Parcel weight must be positive and finite.")
            if not 0 <= parcel.earliest_slot <= parcel.latest_slot < self.time_slots:
                raise ValueError(f"Invalid time window for parcel {parcel.parcel_id}.")
        for table in (self.route_costs, self.segment_tolls):
            for key, cost in table.items():
                if (not isinstance(key, tuple) or len(key) != 2
                        or not all(isinstance(item, str) for item in key) or key[0] == key[1]):
                    raise ValueError("Route-cost keys must be directed (origin, destination) pairs.")
                if not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
                    raise ValueError("Route costs must be finite and non-negative.")

    # ---------------------------------------------------------------- tours
    def tour_info(self, destinations):
        """(tour, cost, toll) of the cheapest closed depot tour, or None."""
        stops = frozenset(destinations)
        if stops in self._tours:
            return self._tours[stops]
        if not stops:
            info = ((), 0.0, 0.0)
        elif not self.route_costs:
            info = ((DEPOT, *sorted(stops), DEPOT), 0.0, 0.0)
        else:
            info = None
            for order in permutations(sorted(stops)):
                path = (DEPOT, *order, DEPOT)
                legs = list(zip(path, path[1:]))
                if any(leg not in self.route_costs for leg in legs):
                    continue
                cost = sum(self.route_costs[leg] for leg in legs)
                if info is None or cost < info[1]:
                    toll = sum(self.segment_tolls.get(leg, 0.0) for leg in legs)
                    info = (path, cost, toll)
        self._tours[stops] = info
        return info

    def best_vehicle_tour(self, destinations):
        """Return (tour, cost) of the cheapest closed depot tour, or None."""
        info = self.tour_info(destinations)
        return None if info is None else (info[0], info[1])

    def tour_toll(self, destinations):
        info = self.tour_info(destinations)
        return 0.0 if info is None else info[2]

    def route_is_feasible(self, destinations) -> bool:
        """Constraint (d): the closed tour exists and fits the slot budget."""
        info = self.tour_info(destinations)
        return (info is not None and info[1] <= self.max_route_cost
                and info[1] <= self.slot_travel_budget)

    def depot_capacity(self, slot):
        return 0 if slot in self.depot_closed_slots else self.depot_capacity_per_slot

    # --------------------------------------------------------------- domains
    def domain(self, parcel: Parcel):
        """Values that satisfy the unary rules (a), (b), (c), (d) and outages."""
        if not self.route_is_feasible((parcel.destination,)):
            return []
        values = []
        for vehicle in self.vehicles:
            if parcel.parcel_class not in vehicle.compatible_classes:
                continue
            if parcel.weight > vehicle.capacity:
                continue
            for slot in range(max(parcel.earliest_slot, self.first_slot),
                              parcel.latest_slot + 1):
                if self.depot_capacity(slot) < 1:
                    continue
                if (vehicle.vehicle_id, slot) in self.unavailable:
                    continue
                values.append((vehicle.vehicle_id, slot))
        return values


class _State:
    """Incremental bookkeeping of a (partial) assignment."""

    def __init__(self, problem):
        self.problem = problem
        self.vehicles = {v.vehicle_id: v for v in problem.vehicles}
        self.parcels = {p.parcel_id: p for p in problem.parcels}
        self.assignment = {}
        self.weight = Counter()          # (v, s) -> load
        self.stops = {}                  # (v, s) -> Counter of destinations
        self.members = {}                # (v, s) -> set of parcel ids
        self.departures = {}             # s -> Counter of vehicles (parcel counts)
        self.toll = Counter()            # v -> toll paid over the day

    def _group_toll(self, key, extra=None, remove=None):
        stops = Counter(self.stops.get(key, ()))
        if extra:
            stops[extra] += 1
        if remove:
            stops[remove] -= 1
            if stops[remove] <= 0:
                del stops[remove]
        return self.problem.tour_toll(stops), stops

    def add(self, parcel_id, value):
        parcel = self.parcels[parcel_id]
        vehicle_id, slot = value
        before = self.problem.tour_toll(self.stops.get(value, ()))
        self.assignment[parcel_id] = value
        self.weight[value] += parcel.weight
        self.stops.setdefault(value, Counter())[parcel.destination] += 1
        self.members.setdefault(value, set()).add(parcel_id)
        self.departures.setdefault(slot, Counter())[vehicle_id] += 1
        self.toll[vehicle_id] += self.problem.tour_toll(self.stops[value]) - before

    def remove(self, parcel_id):
        parcel = self.parcels[parcel_id]
        value = self.assignment.pop(parcel_id)
        vehicle_id, slot = value
        before = self.problem.tour_toll(self.stops[value])
        self.weight[value] -= parcel.weight
        stops = self.stops[value]
        stops[parcel.destination] -= 1
        if stops[parcel.destination] <= 0:
            del stops[parcel.destination]
        self.members[value].discard(parcel_id)
        departures = self.departures[slot]
        departures[vehicle_id] -= 1
        if departures[vehicle_id] <= 0:
            del departures[vehicle_id]
        self.toll[vehicle_id] += self.problem.tour_toll(stops) - before
        if not self.members[value]:
            del self.members[value], self.stops[value], self.weight[value]
        return value

    def can_add(self, parcel_id, value):
        """Check the binary/group rules (c), (d), (e), (f) and the callback."""
        problem = self.problem
        parcel = self.parcels[parcel_id]
        vehicle_id, slot = value
        vehicle = self.vehicles.get(vehicle_id)
        if vehicle is None:
            return False
        if self.weight[value] + parcel.weight > vehicle.capacity:                  # (c)
            return False
        current = self.stops.get(value, Counter())
        if parcel.destination not in current:
            new_stops = set(current) | {parcel.destination}
            if not problem.route_is_feasible(new_stops):                           # (d)
                return False
            if problem.toll_budget_per_vehicle < float("inf"):                     # (f)
                change = problem.tour_toll(new_stops) - problem.tour_toll(current)
                if self.toll[vehicle_id] + change > problem.toll_budget_per_vehicle + 1e-9:
                    return False
        departures = self.departures.get(slot, Counter())
        if vehicle_id not in departures and len(departures) >= problem.depot_capacity(slot):  # (e)
            return False
        if problem.extra_constraint is not None:
            proposed = dict(self.assignment)
            proposed[parcel_id] = value
            if not problem.extra_constraint(problem, proposed):
                return False
        return True

    # -------------------------------------------------- violation accounting
    def group_violations(self, key):
        if key not in self.members:
            return 0
        vehicle = self.vehicles[key[0]]
        return (int(self.weight[key] > vehicle.capacity + 1e-9)
                + int(not self.problem.route_is_feasible(self.stops[key])))

    def slot_violations(self, slot):
        return int(len(self.departures.get(slot, ())) > self.problem.depot_capacity(slot))

    def vehicle_violations(self, vehicle_id):
        return int(self.toll[vehicle_id] > self.problem.toll_budget_per_vehicle + 1e-9)

    # Graded penalties guide min-conflicts: how far a rule is broken, not
    # only whether it is broken (overload units, extra departures, toll excess).
    def group_penalty(self, key):
        if key not in self.members:
            return 0.0
        vehicle = self.vehicles[key[0]]
        return (max(0.0, self.weight[key] - vehicle.capacity)
                + 2.0 * (not self.problem.route_is_feasible(self.stops[key])))

    def slot_penalty(self, slot):
        return float(max(0, len(self.departures.get(slot, ())) - self.problem.depot_capacity(slot)))

    def vehicle_penalty(self, vehicle_id):
        return max(0.0, self.toll[vehicle_id] - self.problem.toll_budget_per_vehicle) / 2.0

    def local_penalty(self, values):
        groups = set(values)
        # Tiny tie-break (never outweighs a broken rule): prefer fuller trips,
        # which empties small trips and so frees depot slots and tolls.
        concentration = -0.01 * sum(self.weight[key] ** 2 for key in groups if key in self.members)
        return (concentration + sum(self.group_penalty(key) for key in groups)
                + sum(self.slot_penalty(slot) for slot in {value[1] for value in values})
                + sum(self.vehicle_penalty(v) for v in {value[0] for value in values}))

    def local_violations(self, values):
        groups = set(values)
        slots = {value[1] for value in values}
        vehicles = {value[0] for value in values}
        return (sum(self.group_violations(key) for key in groups)
                + sum(self.slot_violations(slot) for slot in slots)
                + sum(self.vehicle_violations(v) for v in vehicles))

    def total_violations(self):
        total = (sum(self.group_violations(key) for key in self.members)
                 + sum(self.slot_violations(slot) for slot in self.departures)
                 + sum(self.vehicle_violations(v) for v in self.vehicles))
        if self.problem.extra_constraint is not None:
            total += int(not self.problem.extra_constraint(self.problem, dict(self.assignment)))
        return total

    def is_conflicted(self, parcel_id):
        value = self.assignment[parcel_id]
        return bool(self.group_violations(value) or self.slot_violations(value[1])
                    or self.vehicle_violations(value[0]))


def _unary_ok(problem, parcel, value, vehicles):
    vehicle_id, slot = value
    vehicle = vehicles.get(vehicle_id)
    return (vehicle is not None
            and parcel.parcel_class in vehicle.compatible_classes
            and parcel.weight <= vehicle.capacity
            and parcel.earliest_slot <= slot <= parcel.latest_slot
            and problem.first_slot <= slot
            and problem.depot_capacity(slot) > 0
            and (vehicle_id, slot) not in problem.unavailable
            and problem.route_is_feasible((parcel.destination,)))


def is_consistent(problem, assignment, parcel, value):
    """Whether adding parcel=value to a partial assignment breaks a rule."""
    vehicles = {v.vehicle_id: v for v in problem.vehicles}
    if not _unary_ok(problem, parcel, value, vehicles):
        return False
    state = _State(problem)
    for parcel_id, existing in assignment.items():
        if parcel_id != parcel.parcel_id:
            state.add(parcel_id, existing)
    return state.can_add(parcel.parcel_id, value)


def count_violations(problem, assignment):
    """Number of broken constraints in a (possibly incomplete) assignment.

    A missing parcel counts as one violation; each unary rule a parcel breaks
    counts once; each overloaded trip, infeasible tour, overfull depot slot
    and over-budget vehicle counts once.
    """
    vehicles = {v.vehicle_id: v for v in problem.vehicles}
    state = _State(problem)
    violations = 0
    for parcel in problem.parcels:
        value = assignment.get(parcel.parcel_id)
        if value is None:
            violations += 1
            continue
        if value[0] not in vehicles:
            violations += 1
            continue
        violations += int(not _unary_ok(problem, parcel, value, vehicles))
        state.add(parcel.parcel_id, value)
    return violations + state.total_violations()


def _result(success, state, started, **extra):
    return {"success": success, "assignment": dict(state.assignment) if success else {},
            "runtime_seconds": perf_counter() - started, **extra}


def solve_backtracking(problem, *, time_limit=60.0, node_limit=2_000_000):
    """Backtracking search with MRV variable ordering and forward checking.

    Value ordering prefers a vehicle that already leaves in that slot (fewer
    depot departures), then earlier slots. Stops after ``time_limit`` seconds
    or ``node_limit`` expanded nodes and reports ``timed_out``.
    """
    problem.validate()
    started = perf_counter()
    state = _State(problem)
    domains = {parcel.parcel_id: problem.domain(parcel) for parcel in problem.parcels}
    counters = {"nodes_expanded": 0, "assignments_tried": 0, "backtracks": 0}
    if any(not values for values in domains.values()):
        return _result(False, state, started, timed_out=False, **counters)
    timed_out = False

    def order(values):
        return sorted(values, key=lambda value: (value[0] not in state.departures.get(value[1], ()),
                                                 value[1], value[0]))

    def backtrack(current):
        nonlocal timed_out
        if len(state.assignment) == len(problem.parcels):
            return True
        if (counters["nodes_expanded"] >= node_limit
                or perf_counter() - started > time_limit):
            timed_out = True
            return False
        counters["nodes_expanded"] += 1
        # MRV: the unassigned parcel with the fewest legal values left.
        parcel_id = min(current, key=lambda key: (len(current[key]), key))
        rest = {key: values for key, values in current.items() if key != parcel_id}
        for value in order(current[parcel_id]):
            counters["assignments_tried"] += 1
            if not state.can_add(parcel_id, value):
                continue
            state.add(parcel_id, value)
            # Forward checking: prune values that are now illegal.
            pruned, wiped = {}, False
            for key, values in rest.items():
                kept = [item for item in values if state.can_add(key, item)]
                if not kept:
                    wiped = True
                    break
                pruned[key] = kept
            if not wiped and backtrack(pruned):
                return True
            state.remove(parcel_id)
            counters["backtracks"] += 1
            if timed_out:
                return False
        return False

    success = backtrack(domains)
    return _result(success, state, started, timed_out=timed_out, **counters)


def solve_min_conflicts(problem, max_steps=10000, seed=42, initial_assignment=None,
                        random_start=False, walk_probability=0.05, restart_after=1000):
    """Min-conflicts local search.

    Start: a supplied assignment, a uniformly random one (``random_start``),
    or a randomized greedy one (each parcel takes its least-conflicting value).
    Each step picks a random conflicted parcel and moves it to the value with
    the fewest conflicts (ties broken at random; a small random-walk
    probability escapes plateaus). With the greedy start, a search that has
    not improved for ``restart_after`` steps restarts from a new greedy start
    (random restarts); ``restarts`` counts them.
    """
    problem.validate()
    started = perf_counter()
    rng = random.Random(seed)
    domains = {parcel.parcel_id: problem.domain(parcel) for parcel in problem.parcels}
    state = _State(problem)
    assignments_tried = 0
    if any(not values for values in domains.values()):
        return _result(False, state, started, steps=0, violations=None,
                       assignments_tried=0, initializer="none")

    def score_after(parcel_id, value):
        """Change in graded conflict penalty if parcel_id moves to value."""
        old = state.assignment.get(parcel_id)
        touched = [value] + ([old] if old else [])
        before = state.local_penalty(touched)
        if old:
            state.remove(parcel_id)
        state.add(parcel_id, value)
        after = state.local_penalty(touched)
        state.remove(parcel_id)
        if old:
            state.add(parcel_id, old)
        return after - before

    def greedy_start():
        nonlocal assignments_tried
        for key in list(state.assignment):
            state.remove(key)
        order_ = list(domains)
        rng.shuffle(order_)
        order_.sort(key=lambda key: len(domains[key]))
        for key in order_:
            scored = []
            for value in domains[key]:
                assignments_tried += 1
                scored.append((score_after(key, value), value))
            best = min(score for score, _ in scored)
            state.add(key, rng.choice([value for score, value in scored if score == best]))

    if initial_assignment is not None:
        if set(initial_assignment) != set(domains) or any(
                initial_assignment[key] not in domains[key] for key in domains):
            raise ValueError("initial_assignment must assign every parcel a domain value.")
        for key, value in initial_assignment.items():
            state.add(key, value)
        initializer = "supplied assignment"
    elif random_start:
        for key, values in domains.items():
            state.add(key, rng.choice(values))
        initializer = "uniform random complete assignment"
    else:
        greedy_start()
        initializer = "randomized greedy (least-conflicting value per parcel)"

    total = state.total_violations()
    best_total, best_assignment = total, dict(state.assignment)
    restarts, run_best, stale = 0, total, 0
    for step in range(max_steps + 1):
        if total == 0:
            return {"success": True, "assignment": dict(state.assignment), "steps": step,
                    "assignments_tried": assignments_tried, "violations": 0,
                    "restarts": restarts,
                    "initializer": initializer,
                    "runtime_seconds": perf_counter() - started}
        if step == max_steps:
            break
        conflicted = [key for key in state.assignment if state.is_conflicted(key)]
        if not conflicted:          # only the callback is violated
            conflicted = list(state.assignment)
        parcel_id = rng.choice(conflicted)
        if rng.random() < walk_probability:
            choice = rng.choice(domains[parcel_id])
        else:
            best_delta, candidates = None, []
            for value in domains[parcel_id]:
                assignments_tried += 1
                delta = score_after(parcel_id, value)
                if best_delta is None or delta < best_delta:
                    best_delta, candidates = delta, [value]
                elif delta == best_delta:
                    candidates.append(value)
            choice = rng.choice(candidates)
        state.remove(parcel_id)
        state.add(parcel_id, choice)
        total = state.total_violations()
        if total < best_total:
            best_total, best_assignment = total, dict(state.assignment)
        if total < run_best:
            run_best, stale = total, 0
        else:
            stale += 1
        if (stale >= restart_after and initial_assignment is None and not random_start):
            greedy_start()
            restarts += 1
            total = run_best = state.total_violations()
            stale = 0

    return {"success": False, "assignment": best_assignment, "steps": max_steps,
            "assignments_tried": assignments_tried, "violations": best_total,
            "restarts": restarts,
            "initializer": initializer, "runtime_seconds": perf_counter() - started}
