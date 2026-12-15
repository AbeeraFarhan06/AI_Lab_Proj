"""Hand-checkable delivery transitions; fragile/toll values are DEMO proposals."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from src.delivery import DeliveryProblem
from src.state import Action, DeliveryState, Direction
from src.twists import FragileRules, TollGate, TollRules

COSTS = np.array([2, 6, 7, 9], dtype=float)


def action(direction, careful=False):
    return Action(Direction(direction), careful)


def walk(problem, directions):
    state = problem.initial_state()
    movement_cost = toll_paid = 0
    for direction in directions:
        outcome = problem.transition(state, action(direction))
        assert outcome is not None
        movement_cost += outcome.movement_cost
        toll_paid += outcome.toll_paid
        state = outcome.next_state
    return state, movement_cost, toll_paid


def fragile_demo(**changes):
    """Proposal fixture only: P2, health 3, mud/ford damage 1, protection +3."""
    rules = FragileRules(2, 3, frozenset({2, 3}), 1, 3)
    return replace(rules, **changes)


def test_states_distinguish_progress_budget_and_health_and_are_immutable():
    state = DeliveryState((0, 0), frozenset(), 5, 3)
    variants = {
        state, replace(state, delivered_stops=frozenset({1})),
        replace(state, remaining_budget=4), replace(state, fragile_health=2),
    }
    assert len(variants) == 4
    assert state == DeliveryState((0, 0), frozenset(), 5, 3)
    with pytest.raises(FrozenInstanceError):
        state.remaining_budget = 4


def test_edges_obstacles_and_deterministic_action_order():
    problem = DeliveryProblem(np.array([[0, -1], [1, 0]]), COSTS, (0, 0), ((1, 1),))
    start = problem.initial_state()
    assert problem.transition(start, action("UP")) is None
    assert problem.transition(start, action("LEFT")) is None
    assert problem.transition(start, action("RIGHT")) is None
    assert [outcome.action.direction for outcome in problem.successors(start)] == [Direction.DOWN]
    assert problem.transition(start, action("DOWN")).terrain_cost == 6
    assert start.position == (0, 0)


def test_state_uses_destination_cost_and_goal_does_not_require_depot_return():
    problem = DeliveryProblem(np.array([[3, 1, 2, 0]]), COSTS, (0, 0), ((0, 1), (0, 3)))
    state, cost, toll = walk(problem, ["RIGHT", "RIGHT", "RIGHT"])
    assert cost == 6 + 7 + 2  # Starting ford cost 9 is not charged.
    assert toll == 0
    assert state.delivered_stops == frozenset({1, 2})
    assert state.position != problem.start
    assert problem.is_goal(state)
    assert problem.successors(state) == []


def test_revisit_preserves_deliveries_without_duplicating_them():
    problem = DeliveryProblem(np.array([[0, 0, 0]]), COSTS, (0, 0), ((0, 1), (0, 2)))
    state, cost, _ = walk(problem, ["RIGHT", "LEFT", "RIGHT"])
    assert state.delivered_stops == frozenset({1})
    assert cost == 6
    assert not problem.is_goal(state)


def test_stop_at_start_is_delivered_without_entry_charge():
    rules = TollRules(3, (TollGate((0, 0), 2),))
    problem = DeliveryProblem(np.array([[0, 0]]), COSTS, (0, 0), ((0, 0), (0, 1)), rules)
    state = problem.initial_state()
    assert state.delivered_stops == frozenset({1})
    assert state.remaining_budget == 3


def test_toll_expenditure_is_separate_and_reentry_charges_again():
    rules = TollRules(4, (TollGate((0, 1), 2),))
    problem = DeliveryProblem(np.array([[0, 1, 0]]), COSTS, (0, 0), ((0, 2),), rules)
    state, cost, toll = walk(problem, ["RIGHT", "LEFT", "RIGHT"])
    assert cost == 6 + 2 + 6
    assert toll == 4
    assert state.remaining_budget == 0


def test_unaffordable_direct_route_has_a_feasible_detour():
    rules = TollRules(2, (TollGate((0, 1), 3),))
    problem = DeliveryProblem(np.zeros((2, 3), dtype=int), COSTS, (0, 0), ((0, 2),), rules)
    start = problem.initial_state()
    assert problem.transition(start, action("RIGHT")) is None
    assert start.remaining_budget == 2
    finish, cost, toll = walk(problem, ["DOWN", "RIGHT", "RIGHT", "UP"])
    assert problem.is_goal(finish)
    assert cost == 8 and toll == 0 and finish.remaining_budget == 2


@pytest.mark.parametrize("terrain", [2, 3])
def test_normal_rough_entry_damages_but_careful_entry_protects(terrain):
    problem = DeliveryProblem(np.array([[0, terrain, 0]]), COSTS, (0, 0),
                              ((0, 1), (0, 2)), fragile_rules=fragile_demo())
    start = problem.initial_state()
    normal = problem.transition(start, action("RIGHT"))
    careful = problem.transition(start, action("RIGHT", careful=True))
    assert normal.next_state.fragile_health == 2
    assert careful.next_state.fragile_health == 3
    assert normal.movement_cost == COSTS[terrain]
    assert careful.movement_cost == COSTS[terrain] + 3
    assert normal.next_state.delivered_stops == careful.next_state.delivered_stops == frozenset({1})
    assert start.fragile_health == 3


def test_ordinary_road_and_grass_do_not_damage_parcel():
    problem = DeliveryProblem(np.array([[0, 1, 0]]), COSTS, (0, 0),
                              ((0, 1), (0, 2)), fragile_rules=fragile_demo())
    state, _, _ = walk(problem, ["RIGHT", "RIGHT"])
    assert state.fragile_health == 3
    assert problem.is_goal(state)


def test_damage_happens_before_delivery_and_breakage_is_terminal():
    problem = DeliveryProblem(np.array([[0, 0, 2]]), COSTS, (0, 0),
                              ((0, 1), (0, 2)), fragile_rules=fragile_demo(initial_health=1))
    at_p1, _, _ = walk(problem, ["RIGHT"])
    broken = problem.transition(at_p1, action("RIGHT"))
    assert broken.next_state.position == (0, 2)
    assert broken.next_state.fragile_health == 0
    assert broken.next_state.delivered_stops == frozenset({1})
    assert problem.is_failure(broken.next_state)
    assert not problem.is_goal(broken.next_state)
    assert problem.successors(broken.next_state) == []
    protected = problem.transition(at_p1, action("RIGHT", careful=True))
    assert problem.is_goal(protected.next_state)


def test_fragile_parcel_is_not_damaged_after_delivery():
    problem = DeliveryProblem(np.array([[0, 0, 3]]), COSTS, (0, 0),
                              ((0, 2), (0, 1)), fragile_rules=fragile_demo())
    at_p2, _, _ = walk(problem, ["RIGHT"])
    assert at_p2.delivered_stops == frozenset({2})
    assert problem.transition(at_p2, action("RIGHT", careful=True)) is None
    outcome = problem.transition(at_p2, action("RIGHT"))
    assert outcome.next_state.fragile_health == 3
    assert outcome.movement_cost == 9
    assert problem.is_goal(outcome.next_state)


def test_toll_and_fragile_protection_are_applied_in_same_transition():
    rules = TollRules(2, (TollGate((0, 1), 2),))
    problem = DeliveryProblem(np.array([[0, 2, 0]]), COSTS, (0, 0),
                              ((0, 1), (0, 2)), rules, fragile_demo())
    outcome = problem.transition(problem.initial_state(), action("RIGHT", careful=True))
    assert outcome.next_state.remaining_budget == 0
    assert outcome.next_state.fragile_health == 3
    assert outcome.terrain_cost == 7 and outcome.protection_cost == 3
    assert outcome.toll_paid == 2 and outcome.movement_cost == 10


def test_proposal_values_are_adjustable():
    rules = fragile_demo(initial_health=5, rough_terrain_codes=frozenset({1}),
                         damage_per_entry=2, careful_extra_cost=4)
    problem = DeliveryProblem(np.array([[0, 1, 0]]), COSTS, (0, 0),
                              ((0, 1), (0, 2)), fragile_rules=rules)
    start = problem.initial_state()
    assert problem.transition(start, action("RIGHT")).next_state.fragile_health == 3
    assert problem.transition(start, action("RIGHT", True)).movement_cost == 10


def test_no_implicit_fragile_rules():
    problem = DeliveryProblem.from_instance()
    assert problem.initial_state().fragile_health is None
    assert all(not outcome.action.careful for outcome in problem.successors(problem.initial_state()))


def test_real_grid_first_moves_have_expected_costs():
    problem = DeliveryProblem.from_instance()
    start = problem.initial_state()
    assert start.position == (4, 3) and start.delivered_stops == frozenset()
    for outcome in problem.successors(start):
        row, col = outcome.next_state.position
        assert abs(row - 4) + abs(col - 3) == 1
        assert np.isfinite(problem.entry_costs[row, col])
        assert outcome.terrain_cost == COSTS[problem.grid[row, col]]
    assert problem.transition(start, action("LEFT")) is None
    assert problem.transition(start, action("RIGHT")) is None


def test_five_deliveries_are_tracked_in_one_problem():
    problem = DeliveryProblem(np.zeros((1, 6), dtype=int), COSTS, (0, 0),
                              tuple((0, col) for col in range(1, 6)))
    state, cost, _ = walk(problem, ["RIGHT"] * 5)
    assert state.delivered_stops == frozenset({1, 2, 3, 4, 5})
    assert problem.is_goal(state) and cost == 10


def test_problem_owns_readonly_copy_of_grid():
    grid = np.array([[0, 0]])
    problem = DeliveryProblem(grid, COSTS, (0, 0), ((0, 1),))
    grid[0, 1] = -1
    assert problem.grid[0, 1] == 0
    with pytest.raises(ValueError):
        problem.grid[0, 1] = 2


@pytest.mark.parametrize("changes", [
    {"remaining_budget": -1}, {"fragile_health": -1},
    {"delivered_stops": frozenset({0})}, {"position": (0.5, 0)},
])
def test_malformed_states_are_rejected(changes):
    with pytest.raises(ValueError):
        replace(DeliveryState((0, 0), frozenset(), 0), **changes)


@pytest.mark.parametrize("changes", [
    {"remaining_budget": 1}, {"delivered_stops": frozenset({2})},
    {"position": (9, 9)}, {"fragile_health": 3},
])
def test_state_inconsistent_with_problem_is_rejected(changes):
    problem = DeliveryProblem(np.array([[0, 0]]), COSTS, (0, 0), ((0, 1),))
    with pytest.raises(ValueError):
        problem.successors(replace(problem.initial_state(), **changes))


def test_invalid_rule_locations_and_broken_delivery_are_rejected():
    grid = np.array([[0, -1], [0, 0]])
    with pytest.raises(ValueError, match="blocked"):
        DeliveryProblem(grid, COSTS, (0, 0), ((1, 1),), TollRules(2, (TollGate((0, 1), 1),)))
    with pytest.raises(ValueError, match="stop ID"):
        DeliveryProblem(grid, COSTS, (0, 0), ((1, 1),), fragile_rules=fragile_demo())
    problem = DeliveryProblem(grid, COSTS, (0, 0), ((1, 0), (1, 1)), fragile_rules=fragile_demo())
    with pytest.raises(ValueError, match="broken"):
        problem.is_goal(DeliveryState((1, 1), frozenset({1, 2}), 0, 0))


def test_invalid_twist_parameters_are_rejected():
    with pytest.raises(ValueError):
        TollRules(-1)
    with pytest.raises(ValueError):
        TollGate((0, 1), -2)
    with pytest.raises(ValueError, match="distinct"):
        TollRules(5, (TollGate((0, 1), 2), TollGate((0, 1), 3)))
    with pytest.raises(ValueError):
        fragile_demo(initial_health=0)
    with pytest.raises(ValueError):
        fragile_demo(careful_extra_cost=float("nan"))
