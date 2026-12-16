"""The OEL planner as a small reusable interface for the semester project.

The project brief asks for two entry points that every other task can call:

    plan(start, goals) -> list of (row, col) cells visiting every goal, or None
    cost(a, b)         -> travel cost of the cheapest route from cell a to cell b

Both wrap the from-scratch search in ``src.search`` on the instructor's city
(``instance.json`` + ``grid_<id>.npy``). ``terrain_costs`` may be passed to
plan with modified costs, e.g. the risk-aware costs of Task 3.
"""
from __future__ import annotations

from functools import lru_cache
from math import inf

import numpy as np

from src.delivery import DeliveryProblem
from src.search import plan_route
from src.world import load_instance


@lru_cache(maxsize=1)
def city():
    """Return (instance, grid, terrain_costs) for the configured OEL city."""
    return load_instance()


def _cell(position):
    row, col = (int(value) for value in position)
    return row, col


def _problem(start, goals, terrain_costs=None):
    _, grid, terrain = city()
    costs = terrain if terrain_costs is None else np.asarray(terrain_costs, dtype=float)
    return DeliveryProblem(grid, costs, _cell(start), tuple(_cell(goal) for goal in goals))


def plan(start, goals, *, algorithm="astar", heuristic="custom", terrain_costs=None):
    """Plan a route from ``start`` that visits every cell in ``goals``.

    Returns the list of visited cells (including ``start``) or ``None`` if the
    planner finds no route within its search limits.
    """
    start = _cell(start)
    goals = [_cell(goal) for goal in goals if _cell(goal) != start]
    if not goals:
        return [start]
    result = plan_route(_problem(start, list(dict.fromkeys(goals)), terrain_costs),
                        algorithm=algorithm, heuristic=heuristic, measure_memory=False)
    if result.status != "success":
        return None
    return [state.position for state in result.states]


@lru_cache(maxsize=4096)
def _cost(a, b):
    if a == b:
        return 0.0
    result = plan_route(_problem(a, [b]), algorithm="ucs", heuristic="zero",
                        measure_memory=False)
    return float(result.total_cost) if result.status == "success" else inf


def cost(a, b):
    """Cheapest travel cost from cell ``a`` to cell ``b`` (UCS, exact); ``inf`` if unreachable."""
    return _cost(_cell(a), _cell(b))


if __name__ == "__main__":
    from src.branding import team_stamp

    instance, _, _ = city()
    start, stops = tuple(instance["start"]), [tuple(s) for s in instance["delivery_stops"]]
    print(team_stamp())
    route = plan(start, stops)
    print(f"plan({start}, {stops}) -> {len(route) - 1} moves")
    for index, stop in enumerate(stops, start=1):
        print(f"cost(depot, P{index}) = {cost(start, stop):.1f}")
