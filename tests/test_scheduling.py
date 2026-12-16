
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


def _toll_problem(budget):
    return SchedulingProblem(
        vehicles=(Vehicle("V0", 6, frozenset({"standard"})),),
        parcels=(Parcel("P1", "standard", 1, "A", 0, 1), Parcel("P2", "standard", 1, "B", 0, 1)),
        time_slots=2, depot_capacity_per_slot=1,
        route_costs={(o, d): 1 for o in (DEPOT, "A", "B") for d in (DEPOT, "A", "B") if o != d},
        slot_travel_budget=2.5,                       # one stop per trip only
        segment_tolls={(DEPOT, "A"): 3, ("A", DEPOT): 3, (DEPOT, "B"): 2, ("B", DEPOT): 2},
        toll_budget_per_vehicle=budget)


def test_toll_budget_rule_f_is_respected():
    assert solve_backtracking(_toll_problem(10))["success"] is True    # 6 + 4 tolls
    assert solve_backtracking(_toll_problem(9))["success"] is False
    assert solve_min_conflicts(_toll_problem(9), max_steps=200)["success"] is False


def test_depot_outage_and_breakdown_remove_values():
    problem = SchedulingProblem(
        vehicles=(Vehicle("V0", 6, frozenset({"standard"})), Vehicle("V1", 6, frozenset({"standard"}))),
        parcels=(Parcel("P1", "standard", 1, "A", 0, 2),),
        time_slots=3, depot_capacity_per_slot=2,
        depot_closed_slots=frozenset({0}), unavailable=frozenset({("V0", 1), ("V0", 2)}))
    assert set(problem.domain(problem.parcels[0])) == {("V1", 1), ("V1", 2)}
    assignment = solve_backtracking(problem)["assignment"]
    assert assignment["P1"][0] == "V1" and assignment["P1"][1] >= 1
    assert count_violations(problem, {"P1": ("V0", 0)}) >= 1


def test_city_instance_daily_and_stress_are_solved():
    from src.city_scheduler import city_problems, load_project_settings
    from src.world import load_instance

    instance, _, _ = load_instance()
    daily, stress, _, _ = city_problems(load_project_settings(instance), instance)
    assert len(daily.parcels) == 57 and len(stress.parcels) == 147
    result = solve_backtracking(daily)
    assert result["success"] and count_violations(daily, result["assignment"]) == 0
    local = solve_min_conflicts(stress, max_steps=5000, seed=42)
    assert local["success"] and count_violations(stress, local["assignment"]) == 0
