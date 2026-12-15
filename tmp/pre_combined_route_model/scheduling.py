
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
from time import perf_counter
from typing import Callable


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
    route_costs: dict[tuple[str, str], float] = field(default_factory=dict)
    max_route_cost: float = float("inf")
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
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError(
                    "Route-cost keys must be (destination, vehicle_id) tuples."
                )
            if not isinstance(cost, (int, float)):
                raise ValueError("Route costs must be numeric.")
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Route costs must be finite and non-negative.")

    def route_is_feasible(self, parcel: Parcel, vehicle_id: str) -> bool:
        """Check route feasibility when route-cost data is supplied.

        An entirely empty route_costs dictionary disables this optional
        constraint. Once route data is supplied, a missing route is
        considered infeasible rather than being treated as free travel.
        """
        if not self.route_costs:
            return True

        key = (parcel.destination, vehicle_id)
        route_cost = self.route_costs.get(key)

        if route_cost is None:
            return False

        return route_cost <= self.max_route_cost

    def domain(self, parcel: Parcel):
        """Generate all possible (vehicle_id, time_slot) values."""
        values = []

        for vehicle in self.vehicles:
            if parcel.parcel_class not in vehicle.compatible_classes:
                continue

            if parcel.weight > vehicle.capacity:
                continue

            if not self.route_is_feasible(parcel, vehicle.vehicle_id):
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

    if not problem.route_is_feasible(parcel, vehicle_id):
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

        if not problem.route_is_feasible(parcel, vehicle_id):
            violations += 1

        key = (vehicle_id, slot)
        slot_weights[key] = slot_weights.get(key, 0.0) + parcel.weight
        slot_departures.setdefault(slot, set()).add(vehicle_id)

    for (vehicle_id, _), weight in slot_weights.items():
        if weight > _vehicle(problem, vehicle_id).capacity:
            violations += 1

    for departures in slot_departures.values():
        if len(departures) > problem.depot_capacity_per_slot:
            violations += 1

    if problem.extra_constraint is not None:
        if not problem.extra_constraint(problem, assignment):
            violations += 1

    return violations


def solve_min_conflicts(
    problem,
    max_steps=10000,
    seed=42,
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

    assignment = {
        parcel_id: rng.choice(values)
        for parcel_id, values in domains.items()
    }

    for step in range(max_steps + 1):
        violations = count_violations(problem, assignment)

        if violations == 0:
            return {
                "success": True,
                "assignment": dict(assignment),
                "steps": step,
                "violations": 0,
                "runtime_seconds": perf_counter() - started,
            }

        if step == max_steps:
            break

        parcel_id = rng.choice(list(domains))
        parcel = _parcel(problem, parcel_id)

        best_values = []
        best_score = float("inf")

        for value in domains[parcel_id]:
            candidate = dict(assignment)
            candidate[parcel_id] = value
            score = count_violations(problem, candidate)

            if score < best_score:
                best_score = score
                best_values = [value]
            elif score == best_score:
                best_values.append(value)

        if best_values:
            assignment[parcel_id] = rng.choice(best_values)

    return {
        "success": False,
        "assignment": dict(assignment),
        "steps": max_steps,
        "violations": count_violations(problem, assignment),
        "runtime_seconds": perf_counter() - started,
    }
