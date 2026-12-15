import numpy as np
import pytest

from src.delivery import DeliveryProblem
from src.heuristics import NAMES, make_heuristic
from src.search import ALGORITHMS, SearchLimits, plan_route
from src.state import Action, Direction
from src.twists import FragileRules, TollGate, TollRules
from src.observation import UNKNOWN, observe, planning_problem

COSTS = np.array([2, 6, 7, 9], dtype=float)


def weighted_problem():
    return DeliveryProblem(np.array([[0, 3, 3, 0], [0, 0, 0, 0]]), COSTS, (0, 0), ((0, 3),))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_all_algorithms_return_replayable_multistop_routes(algorithm):
    problem = DeliveryProblem(np.zeros((2, 3), dtype=int), COSTS, (0, 0), ((0, 2), (1, 0)))
    result = plan_route(problem, algorithm=algorithm, depth_limit=6)
    assert result.status == "success"
    state = problem.initial_state()
    cost = 0
    for index, action in enumerate(result.actions):
        transition = problem.transition(state, action)
        assert transition is not None
        state = transition.next_state
        assert state == result.states[index + 1]
        cost += transition.movement_cost
    assert problem.is_goal(state) and result.total_cost == cost


def test_bfs_minimizes_moves_ucs_minimizes_cost_and_zero_astar_matches():
    problem = weighted_problem()
    bfs = plan_route(problem, algorithm="bfs")
    ucs = plan_route(problem, algorithm="ucs")
    astar = plan_route(problem, heuristic="zero")
    assert bfs.solution_depth == 3 and bfs.total_cost == 20
    assert ucs.solution_depth == 5 and ucs.total_cost == 10
    assert astar.total_cost == ucs.total_cost


def test_dls_cutoff_ids_iterations_and_dead_end_failure():
    result = plan_route(weighted_problem(), algorithm="dls", depth_limit=2)
    assert result.status == "cutoff" and result.total_cost is None
    ids = plan_route(weighted_problem(), algorithm="ids", depth_limit=5)
    assert ids.status == "success" and ids.solution_depth == 3
    assert [row["depth"] for row in ids.iterations] == [0, 1, 2, 3]
    assert ids.nodes_expanded == sum(row["expanded"] for row in ids.iterations)
    problem = DeliveryProblem(np.array([[0, -1, 0]]), COSTS, (0, 0), ((0, 2),))
    assert plan_route(problem, algorithm="ids").status == "unreachable"


def test_limits_are_not_reported_as_unreachable():
    assert plan_route(weighted_problem(), limits=SearchLimits(max_expansions=1)).status == "expansion_limit"
    assert plan_route(weighted_problem(), limits=SearchLimits(memory_limit_bytes=1)).status == "memory_limit"
    assert plan_route(weighted_problem(), limits=SearchLimits(max_seconds=1e-12)).status == "timeout"


@pytest.mark.parametrize("algorithm", ["bfs", "ucs", "astar", "ids"])
def test_cost_constraint_keeps_feasible_cheaper_detour(algorithm):
    result = plan_route(weighted_problem(), algorithm=algorithm, max_cost=10, depth_limit=6)
    assert result.status == "success" and result.total_cost == 10


def test_first_stop_and_avoided_terrain_change_actual_transitions():
    problem = DeliveryProblem(np.array([[0, 0, 0], [0, 2, 0]]), COSTS, (0, 0),
                              ((0, 1), (0, 2)), first_stop=2, avoid_terrain=frozenset({2}))
    result = plan_route(problem)
    first_delivery = next(s.delivered_stops for s in result.states if s.delivered_stops)
    assert first_delivery == frozenset({2})
    assert all(problem.grid[s.position] != 2 for s in result.states)
    assert problem.is_goal(result.states[-1])


def test_custom_is_admissible_consistent_and_matches_ucs_with_resources():
    problem = DeliveryProblem(np.array([[0, 2, 3, 0], [0, 2, 3, 0]]), COSTS, (0, 0),
                              ((1, 0), (0, 3)), TollRules(5, (TollGate((0, 1), 2),)),
                              FragileRules(2, 1, frozenset({2, 3}), 1, 3))
    frontier = [problem.initial_state()]
    seen = set(frontier)
    h = make_heuristic(problem)
    for state in frontier:
        optimal = plan_route(problem, state, algorithm="ucs")
        if optimal.status == "success":
            assert h(state) <= optimal.total_cost + 1e-9
        for transition in problem.successors(state):
            successor = transition.next_state
            if problem.is_failure(successor):
                continue
            assert h(state) <= transition.movement_cost + h(successor) + 1e-9
            if successor not in seen and len(frontier) < 40:
                seen.add(successor)
                frontier.append(successor)
    ucs = plan_route(problem, algorithm="ucs")
    for name in NAMES:
        assert plan_route(problem, heuristic=name).total_cost == ucs.total_cost


def test_hidden_obstacles_cannot_change_knowledge_or_provisional_plan():
    first = np.zeros((3, 5), dtype=int)
    second = first.copy()
    second[0, 3] = -1
    a, b = observe(first, (0, 0), radius=1), observe(second, (0, 0), radius=1)
    assert np.array_equal(a.known_grid, b.known_grid)
    assert a.known_grid[0, 3] == UNKNOWN
    args = (COSTS, (0, 0), ((0, 4),), TollRules(), None)
    pa, pb = planning_problem(a, *args), planning_problem(b, *args)
    assert plan_route(pa).actions == plan_route(pb).actions
    updated = observe(second, (0, 2), b, radius=1)
    assert updated.known_grid[0, 3] == -1 and b.known_grid[0, 3] == UNKNOWN
    assert updated.known_grid[0, 0] == 0  # Knowledge persists outside current view.
