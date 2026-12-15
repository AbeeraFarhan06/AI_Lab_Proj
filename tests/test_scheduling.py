
import pytest

from src.scheduling import (
    DEPOT,
    Vehicle,
    Parcel,
    SchedulingProblem,
    solve_backtracking,
    solve_min_conflicts,
    count_violations,
)


@pytest.fixture
def basic_problem():
    vehicles = (
        Vehicle(
            "V1", 10,
            frozenset({"standard", "fragile"}),
        ),
        Vehicle(
            "V2", 8,
            frozenset({"standard", "cold_chain"}),
        ),
    )

    parcels = (
        Parcel("P1", "standard", 4, "A", 0, 2),
        Parcel("P2", "fragile", 3, "B", 0, 2),
        Parcel("P3", "cold_chain", 5, "C", 1, 3),
    )

    return SchedulingProblem(
        vehicles=vehicles,
        parcels=parcels,
        time_slots=4,
        depot_capacity_per_slot=2,
        route_costs={
            (origin, destination): 0.5
            for origin in (DEPOT, "A", "B", "C")
            for destination in (DEPOT, "A", "B", "C")
            if origin != destination
        },
        max_route_cost=3,
    )


def test_backtracking_finds_valid_schedule(basic_problem):
    result = solve_backtracking(basic_problem)

    assert result["success"] is True
    assert len(result["assignment"]) == 3
    assert count_violations(
        basic_problem, result["assignment"]
    ) == 0


def test_vehicle_compatibility_is_respected(basic_problem):
    result = solve_backtracking(basic_problem)

    assert result["success"] is True

    assignment = result["assignment"]
    assert assignment["P2"][0] == "V1"
    assert assignment["P3"][0] == "V2"


def test_time_windows_are_respected(basic_problem):
    result = solve_backtracking(basic_problem)

    assert result["success"] is True

    for parcel in basic_problem.parcels:
        slot = result["assignment"][parcel.parcel_id][1]
        assert parcel.earliest_slot <= slot <= parcel.latest_slot


def test_vehicle_capacity_is_respected():
    problem = SchedulingProblem(
        vehicles=(
            Vehicle("V1", 5, frozenset({"standard"})),
        ),
        parcels=(
            Parcel("P1", "standard", 4, "A", 0, 0),
            Parcel("P2", "standard", 4, "B", 0, 0),
        ),
        time_slots=1,
        depot_capacity_per_slot=2,
    )

    result = solve_backtracking(problem)

    assert result["success"] is False


def test_depot_capacity_is_respected():
    problem = SchedulingProblem(
        vehicles=(
            Vehicle("V1", 10, frozenset({"standard_a"})),
            Vehicle("V2", 10, frozenset({"standard_b"})),
        ),
        parcels=(
            Parcel("P1", "standard_a", 2, "A", 0, 0),
            Parcel("P2", "standard_b", 2, "B", 0, 0),
        ),
        time_slots=1,
        depot_capacity_per_slot=1,
    )

    result = solve_backtracking(problem)

    assert result["success"] is False


def test_route_cost_limit_is_respected():
    problem = SchedulingProblem(
        vehicles=(
            Vehicle("V1", 10, frozenset({"standard"})),
        ),
        parcels=(
            Parcel("P1", "standard", 2, "A", 0, 0),
        ),
        time_slots=1,
        depot_capacity_per_slot=1,
        route_costs={(DEPOT, "A"): 10, ("A", DEPOT): 10},
        max_route_cost=5,
    )

    result = solve_backtracking(problem)

    assert result["success"] is False


def test_extra_constraint_is_applied():
    def no_two_fragile_parcels(problem, assignment):
        fragile_assignments = [
            value
            for parcel_id, value in assignment.items()
            if next(
                p for p in problem.parcels
                if p.parcel_id == parcel_id
            ).parcel_class == "fragile"
        ]
        return len(fragile_assignments) <= 1

    problem = SchedulingProblem(
        vehicles=(
            Vehicle("V1", 10, frozenset({"fragile"})),
        ),
        parcels=(
            Parcel("P1", "fragile", 2, "A", 0, 1),
            Parcel("P2", "fragile", 2, "B", 0, 1),
        ),
        time_slots=2,
        depot_capacity_per_slot=2,
        extra_constraint=no_two_fragile_parcels,
    )

    result = solve_backtracking(problem)

    assert result["success"] is False


def test_min_conflicts_finds_valid_schedule(basic_problem):
    result = solve_min_conflicts(
        basic_problem,
        max_steps=10000,
        seed=42,
    )

    assert result["success"] is True
    assert count_violations(
        basic_problem, result["assignment"]
    ) == 0


def test_invalid_time_window_is_rejected():
    problem = SchedulingProblem(
        vehicles=(
            Vehicle("V1", 10, frozenset({"standard"})),
        ),
        parcels=(
            Parcel("P1", "standard", 2, "A", 2, 1),
        ),
        time_slots=3,
        depot_capacity_per_slot=1,
    )

    with pytest.raises(ValueError):
        solve_backtracking(problem)


def test_duplicate_parcel_ids_are_rejected():
    problem = SchedulingProblem(
        vehicles=(
            Vehicle("V1", 10, frozenset({"standard"})),
        ),
        parcels=(
            Parcel("P1", "standard", 2, "A", 0, 1),
            Parcel("P1", "standard", 3, "B", 0, 1),
        ),
        time_slots=2,
        depot_capacity_per_slot=1,
    )

    with pytest.raises(ValueError):
        solve_backtracking(problem)

def test_same_vehicle_multiple_parcels_count_as_one_departure():
    problem = SchedulingProblem(
        vehicles=(
            Vehicle("V1", 10, frozenset({"standard"})),
        ),
        parcels=(
            Parcel("P1", "standard", 3, "A", 0, 0),
            Parcel("P2", "standard", 3, "B", 0, 0),
        ),
        time_slots=1,
        depot_capacity_per_slot=1,
    )

    result = solve_backtracking(problem)

    assert result["success"] is True
    assert result["assignment"]["P1"] == ("V1", 0)
    assert result["assignment"]["P2"] == ("V1", 0)


def test_missing_route_cost_is_not_treated_as_free():
    problem = SchedulingProblem(
        vehicles=(
            Vehicle("V1", 10, frozenset({"standard"})),
            Vehicle("V2", 10, frozenset({"standard"})),
        ),
        parcels=(
            Parcel("P1", "standard", 2, "A", 0, 0),
        ),
        time_slots=1,
        depot_capacity_per_slot=2,
        route_costs={(DEPOT, "A"): 5, ("A", DEPOT): 5},
        max_route_cost=10,
    )

    result = solve_backtracking(problem)

    assert result["success"] is True
    assert result["assignment"]["P1"] == ("V1", 0)


def test_missing_routes_make_schedule_infeasible():
    problem = SchedulingProblem(
        vehicles=(
            Vehicle("V1", 10, frozenset({"standard"})),
            Vehicle("V2", 10, frozenset({"standard"})),
        ),
        parcels=(
            Parcel("P1", "standard", 2, "A", 0, 0),
        ),
        time_slots=1,
        depot_capacity_per_slot=2,
        route_costs={(DEPOT, "B"): 5, ("B", DEPOT): 5},
        max_route_cost=10,
    )

    result = solve_backtracking(problem)

    assert result["success"] is False


def test_combined_vehicle_tour_respects_route_budget():
    problem = SchedulingProblem(
        vehicles=(Vehicle("V1", 10, frozenset({"standard"})),),
        parcels=(
            Parcel("P1", "standard", 2, "A", 0, 0),
            Parcel("P2", "standard", 2, "B", 0, 0),
        ),
        time_slots=1,
        depot_capacity_per_slot=1,
        route_costs={
            (DEPOT, "A"): 1,
            ("A", DEPOT): 1,
            (DEPOT, "B"): 1,
            ("B", DEPOT): 1,
            ("A", "B"): 1,
            ("B", "A"): 1,
        },
        max_route_cost=2.5,
    )

    result = solve_backtracking(problem)

    assert result["success"] is False


def test_combined_vehicle_tour_requires_each_route_segment():
    problem = SchedulingProblem(
        vehicles=(Vehicle("V1", 10, frozenset({"standard"})),),
        parcels=(
            Parcel("P1", "standard", 2, "A", 0, 0),
            Parcel("P2", "standard", 2, "B", 0, 0),
        ),
        time_slots=1,
        depot_capacity_per_slot=1,
        route_costs={
            (DEPOT, "A"): 1,
            ("A", DEPOT): 1,
            (DEPOT, "B"): 1,
            ("B", DEPOT): 1,
        },
        max_route_cost=10,
    )

    result = solve_backtracking(problem)

    assert result["success"] is False
