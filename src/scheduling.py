
"""CSP-based fleet scheduling using backtracking, MRV and forward checking.

Each parcel is assigned to a vehicle and a time slot. Constraints cover:
- Parcel time windows
- Vehicle/parcel-class compatibility
- Aggregate vehicle capacity per slot
- UCS route-cost feasibility
- Limited depot departures per slot
- A configurable additional scheduling constraint

Route cost is a weighted path cost, NOT elapsed travel time.

No third-party CSP solver is used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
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
    # Directed shortest-path costs keyed by (origin, destination), where
    # locations are DEPOT or parcel destination labels.
    route_costs: dict[tuple[str, str], float] = field(default_factory=dict)
    max_route_cost: float = float("inf")
    # A slot's travel-time proxy, measured in the OEL planner's weighted cost
    # units. Vehicle tours must finish within this budget before their next
    # assigned slot.
    slot_travel_budget: float = float("inf")
    extra_constraint: Callable | None = None

    def validate(self):
        """Validate problem data before solving."""
        if not self.vehicles:
            raise ValueError("At least one vehicle is required.")
        if not self.parcels:
            raise ValueError("At least one parcel is required.")
        if self.time_slots < 1:
            raise ValueError("time_slots must be positive.")
        if self.depot_capacity_per_slot < 1:
            raise ValueError("depot_capacity_per_slot must be positive.")

        if not isinstance(self.max_route_cost, (int, float)):
            raise ValueError("max_route_cost must be numeric.")
        if math.isnan(self.max_route_cost) or self.max_route_cost < 0:
            raise ValueError("max_route_cost must be non-negative.")
        if (not isinstance(self.slot_travel_budget, (int, float))
                or math.isnan(self.slot_travel_budget)
                or self.slot_travel_budget < 0):
            raise ValueError("slot_travel_budget must be non-negative.")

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
            if not (
                0 <= parcel.earliest_slot
                <= parcel.latest_slot < self.time_slots
            ):
                raise ValueError(
                    f"Invalid time window for parcel {parcel.parcel_id}."
                )

        for key, cost in self.route_costs.items():
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or not all(isinstance(location, str) for location in key)
                or key[0] == key[1]
            ):
                raise ValueError(
                    "Route-cost keys must be directed "
                    "(origin, destination) location pairs."
                )
            if not isinstance(cost, (int, float)):
                raise ValueError("Route costs must be numeric.")
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Route costs must be finite and non-negative.")

    def best_vehicle_tour(self, destinations):
        """Return the least-cost closed depot tour and its cost.

        Costs are directed. When route data is supplied, every leg must be
        present. An empty route map keeps route feasibility unconstrained.
        """
        stops = tuple(sorted(set(destinations)))
        if not stops:
            return (), 0.0
        if not self.route_costs:
            return (DEPOT, *stops, DEPOT), 0.0

        count = len(stops)

        @lru_cache(maxsize=None)
        def visit(mask, last_index):
            last = stops[last_index]
            if mask == (1 << last_index):
                cost = self.route_costs.get((DEPOT, last))
                if cost is None:
                    return None
                return cost, (DEPOT, last)

            best = None
            previous_mask = mask ^ (1 << last_index)
            for previous_index, previous in enumerate(stops):
                if not previous_mask & (1 << previous_index):
                    continue
                prefix = visit(previous_mask, previous_index)
                leg = self.route_costs.get((previous, last))
                if prefix is None or leg is None:
                    continue
                candidate = (prefix[0] + leg, (*prefix[1], last))
                if best is None or candidate < best:
                    best = candidate
            return best

        best_tour = None
        full_mask = (1 << count) - 1
        for last_index, last in enumerate(stops):
            path_cost = visit(full_mask, last_index)
            return_cost = self.route_costs.get((last, DEPOT))
            if path_cost is None or return_cost is None:
                continue
            candidate = (
                path_cost[0] + return_cost,
                (*path_cost[1], DEPOT),
            )
            if best_tour is None or candidate < best_tour:
                best_tour = candidate
        if best_tour is None:
            return None
        return best_tour[1], best_tour[0]

    def route_is_feasible(self, destinations) -> bool:
        """Check a closed parcel tour fits both route and slot budgets."""
        tour = self.best_vehicle_tour(destinations)
        return (tour is not None and tour[1] <= self.max_route_cost
                and tour[1] <= self.slot_travel_budget)

    def domain(self, parcel: Parcel):
        """Generate all possible (vehicle_id, time_slot) values."""
        values = []

        for vehicle in self.vehicles:
            if parcel.parcel_class not in vehicle.compatible_classes:
                continue

            if parcel.weight > vehicle.capacity:
                continue

            if not self.route_is_feasible((parcel.destination,)):
                continue

            for slot in range(
                parcel.earliest_slot,
                parcel.latest_slot + 1,
            ):
                values.append((vehicle.vehicle_id, slot))

        return values


def _vehicle(problem, vehicle_id):
    return next(
        vehicle for vehicle in problem.vehicles
        if vehicle.vehicle_id == vehicle_id
    )


def _parcel(problem, parcel_id):
    return next(
        parcel for parcel in problem.parcels
        if parcel.parcel_id == parcel_id
    )


def is_consistent(problem, assignment, parcel, value):
    """Check whether assigning a parcel violates any hard constraint."""
    vehicle_id, slot = value

    if vehicle_id not in {v.vehicle_id for v in problem.vehicles}:
        return False

    vehicle = _vehicle(problem, vehicle_id)

    if parcel.parcel_class not in vehicle.compatible_classes:
        return False

    if parcel.weight > vehicle.capacity:
        return False

    if not parcel.earliest_slot <= slot <= parcel.latest_slot:
        return False

    assigned_here = [
        _parcel(problem, parcel_id)
        for parcel_id, assigned_value in assignment.items()
        if assigned_value == value
    ]

    # Vehicle capacity: total assigned parcel weight in this slot.
    total_weight = parcel.weight + sum(
        existing.weight for existing in assigned_here
    )
    if total_weight > vehicle.capacity:
        return False

    destinations = [item.destination for item in assigned_here]
    destinations.append(parcel.destination)
    if not problem.route_is_feasible(destinations):
        return False

    # Depot capacity: number of distinct vehicle departures in this slot.
    departures = {
        assigned_value[0]
        for assigned_value in assignment.values()
        if assigned_value[1] == slot
    }

    if vehicle_id not in departures:
        if len(departures) >= problem.depot_capacity_per_slot:
            return False

    # The callback must support partial assignments because it is also
    # evaluated during forward checking.
    if problem.extra_constraint is not None:
        proposed = dict(assignment)
        proposed[parcel.parcel_id] = value

        if not problem.extra_constraint(problem, proposed):
            return False

    return True


def _select_mrv(problem, unassigned, domains):
    """Select the unassigned parcel with the smallest remaining domain."""
    return min(
        unassigned,
        key=lambda parcel_id: (
            len(domains[parcel_id]),
            parcel_id,
        ),
    )


def _forward_check(problem, assignment, unassigned, domains):
    """Remove values that are no longer legal after an assignment."""
    updated = {
        parcel_id: list(values)
        for parcel_id, values in domains.items()
    }

    for parcel_id in unassigned:
        parcel = _parcel(problem, parcel_id)

        updated[parcel_id] = [
            value for value in updated[parcel_id]
            if is_consistent(problem, assignment, parcel, value)
        ]

        if not updated[parcel_id]:
            return None

    return updated


def solve_backtracking(problem):
    """Solve the CSP using backtracking, MRV and forward checking."""
    problem.validate()
    started = perf_counter()

    domains = {
        parcel.parcel_id: problem.domain(parcel)
        for parcel in problem.parcels
    }

    if any(not values for values in domains.values()):
        return {
            "success": False,
            "assignment": {},
            "nodes_expanded": 0,
            "assignments_tried": 0,
            "runtime_seconds": perf_counter() - started,
        }

    assignment = {}
    nodes_expanded = 0
    assignments_tried = 0

    def backtrack(current_domains):
        nonlocal nodes_expanded, assignments_tried

        if len(assignment) == len(problem.parcels):
            return True

        nodes_expanded += 1

        unassigned = [
            parcel.parcel_id
            for parcel in problem.parcels
            if parcel.parcel_id not in assignment
        ]

        parcel_id = _select_mrv(
            problem, unassigned, current_domains
        )
        parcel = _parcel(problem, parcel_id)

        for value in current_domains[parcel_id]:
            assignments_tried += 1

            if not is_consistent(
                problem, assignment, parcel, value
            ):
                continue

            assignment[parcel_id] = value

            remaining = [
                item for item in unassigned
                if item != parcel_id
            ]

            next_domains = _forward_check(
                problem, assignment, remaining, current_domains
            )

            if next_domains is not None:
                if backtrack(next_domains):
                    return True

            del assignment[parcel_id]

        return False

    success = backtrack(domains)

    return {
        "success": success,
        "assignment": dict(assignment) if success else {},
        "nodes_expanded": nodes_expanded,
        "assignments_tried": assignments_tried,
        "runtime_seconds": perf_counter() - started,
    }


def count_violations(problem, assignment):
    """Count hard-constraint violations in a complete assignment."""
    violations = 0
    slot_weights = {}
    slot_departures = {}
    vehicle_slot_destinations = {}

    for parcel in problem.parcels:
        value = assignment.get(parcel.parcel_id)

        if value is None:
            violations += 1
            continue

        vehicle_id, slot = value

        if vehicle_id not in {
            vehicle.vehicle_id for vehicle in problem.vehicles
        }:
            violations += 1
            continue

        vehicle = _vehicle(problem, vehicle_id)

        if parcel.parcel_class not in vehicle.compatible_classes:
            violations += 1

        if parcel.weight > vehicle.capacity:
            violations += 1

        if not parcel.earliest_slot <= slot <= parcel.latest_slot:
            violations += 1

        key = (vehicle_id, slot)
        slot_weights[key] = slot_weights.get(key, 0.0) + parcel.weight
        slot_departures.setdefault(slot, set()).add(vehicle_id)
        vehicle_slot_destinations.setdefault(key, []).append(
            parcel.destination
        )

    for (vehicle_id, _), weight in slot_weights.items():
        if weight > _vehicle(problem, vehicle_id).capacity:
            violations += 1

    for departures in slot_departures.values():
        if len(departures) > problem.depot_capacity_per_slot:
            violations += 1

    for destinations in vehicle_slot_destinations.values():
        if not problem.route_is_feasible(destinations):
            violations += 1

    if problem.extra_constraint is not None:
        if not problem.extra_constraint(problem, assignment):
            violations += 1

    return violations


def _conflicted_parcels(problem, assignment):
    """Identify variables participating in currently violated group rules."""
    parcels = {parcel.parcel_id: parcel for parcel in problem.parcels}
    groups = {}
    by_slot = {}
    conflicted = set()
    for parcel_id, parcel in parcels.items():
        value = assignment.get(parcel_id)
        if value is None:
            conflicted.add(parcel_id)
            continue
        vehicle_id, slot = value
        if not parcel.earliest_slot <= slot <= parcel.latest_slot:
            conflicted.add(parcel_id)
        if parcel.parcel_class not in _vehicle(problem, vehicle_id).compatible_classes:
            conflicted.add(parcel_id)
        groups.setdefault(value, []).append(parcel)
        by_slot.setdefault(slot, set()).add(vehicle_id)
    for (vehicle_id, _slot), members in groups.items():
        vehicle = _vehicle(problem, vehicle_id)
        destinations = [parcel.destination for parcel in members]
        classes = {parcel.parcel_class for parcel in members}
        if (sum(parcel.weight for parcel in members) > vehicle.capacity
                or not problem.route_is_feasible(destinations)
                or {"fragile", "hazmat"} <= classes):
            conflicted.update(parcel.parcel_id for parcel in members)
    for slot, vehicle_ids in by_slot.items():
        if len(vehicle_ids) > problem.depot_capacity_per_slot:
            conflicted.update(parcel.parcel_id for parcel_id, value in assignment.items()
                              if value[1] == slot)
    return conflicted


def solve_min_conflicts(
    problem,
    max_steps=10000,
    seed=42,
    initial_assignment=None,
):
    """Min-conflicts local search for stress testing.

    Returns a complete assignment only when all hard constraints are met.
    """
    problem.validate()
    started = perf_counter()
    rng = random.Random(seed)

    domains = {
        parcel.parcel_id: problem.domain(parcel)
        for parcel in problem.parcels
    }

    if any(not values for values in domains.values()):
        return {
            "success": False,
            "assignment": {},
            "steps": 0,
            "violations": None,
            "runtime_seconds": perf_counter() - started,
        }

    # Randomized constrained-greedy starts keep the stress run cold-started
    # while avoiding a large random-conflict plateau. The subsequent repair
    # still uses the min-conflicts local-search rule.
    assignments_tried = 0
    assignment = {}
    if initial_assignment is not None:
        assignment = dict(initial_assignment)
        if set(assignment) != set(domains) or any(
            assignment[key] not in domains[key] for key in domains
        ):
            raise ValueError("initial_assignment must assign every parcel a domain value.")
        assignments_tried = len(assignment)
        allow_random_walk = False
    else:
        allow_random_walk = True
        best_start = None
        starts = min(24, max(4, max_steps // 200))
        for _ in range(starts):
            candidate_assignment = {}
            order = list(domains)
            rng.shuffle(order)
            order.sort(key=lambda key: len(domains[key]))
            for parcel_id in order:
                values = list(domains[parcel_id])
                rng.shuffle(values)
                scored = []
                for value in values:
                    assignments_tried += 1
                    candidate = dict(candidate_assignment)
                    candidate[parcel_id] = value
                    scored.append((count_violations(problem, candidate), value))
                best = min(score for score, _ in scored)
                candidate_assignment[parcel_id] = rng.choice(
                    [value for score, value in scored if score == best])
            score = count_violations(problem, candidate_assignment)
            if best_start is None or score < best_start[0]:
                best_start = (score, candidate_assignment)
            if score == 0:
                best_start = (0, candidate_assignment)
                break
        assignment = best_start[1]
    best_assignment = dict(assignment)
    best_violations = count_violations(problem, assignment)
    stagnant = 0
    if initial_assignment is not None and best_violations:
        # Warm-start repair: score the legal one-move neighborhood around a
        # supplied complete assignment as a global min-conflicts tie-break.
        best_neighbor = None
        for parcel_id in sorted(domains):
            for value in domains[parcel_id]:
                candidate = dict(assignment)
                candidate[parcel_id] = value
                score = count_violations(problem, candidate)
                assignments_tried += 1
                if best_neighbor is None or score < best_neighbor[0]:
                    best_neighbor = (score, parcel_id, value)
        if best_neighbor is not None and best_neighbor[0] == 0:
            assignment[best_neighbor[1]] = best_neighbor[2]
            return {
                "success": True, "assignment": dict(assignment), "steps": 1,
                "assignments_tried": assignments_tried, "violations": 0,
                "runtime_seconds": perf_counter() - started,
            }

    for step in range(max_steps + 1):
        violations = count_violations(problem, assignment)

        if violations == 0:
            return {
                "success": True,
                "assignment": dict(assignment),
                "steps": step,
                "assignments_tried": assignments_tried,
                "violations": 0,
                "runtime_seconds": perf_counter() - started,
            }

        if step == max_steps:
            break

        conflicted = _conflicted_parcels(problem, assignment)
        parcel_id = rng.choice(sorted(conflicted or set(domains)))
        parcel = _parcel(problem, parcel_id)

        scored_values = []
        best_score = float("inf")
        for value in domains[parcel_id]:
            assignments_tried += 1
            candidate = dict(assignment)
            candidate[parcel_id] = value
            score = count_violations(problem, candidate)
            if score < best_score:
                best_score = score
                scored_values = [value]
            elif score == best_score:
                scored_values.append(value)

        if scored_values:
            # A small random-walk probability escapes flat plateaus that a
            # purely greedy tie-break can revisit indefinitely.
            assignment[parcel_id] = (rng.choice(domains[parcel_id])
                                     if allow_random_walk and rng.random() < 0.12
                                     else rng.choice(scored_values))
        next_violations = count_violations(problem, assignment)
        if next_violations < best_violations:
            best_violations = next_violations
            best_assignment = dict(assignment)
            stagnant = 0
        else:
            stagnant += 1
        if stagnant >= 75:
            if allow_random_walk:
                assignment = {parcel_id: rng.choice(values)
                              for parcel_id, values in domains.items()}
            else:
                assignment = dict(best_assignment)
            stagnant = 0

    final_assignment = best_assignment if best_violations < count_violations(problem, assignment) else assignment
    return {
        "success": False,
        "assignment": dict(final_assignment),
        "steps": max_steps,
        "assignments_tried": assignments_tried,
        "violations": count_violations(problem, final_assignment),
        "runtime_seconds": perf_counter() - started,
    }
