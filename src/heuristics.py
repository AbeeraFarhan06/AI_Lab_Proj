"""Admissible multi-stop lower bounds, including terrain and parcel protection.

custom = terminal-discounted terrain route bound + destination premiums
         + unavoidable protection. The small stop subset DP has at most
         n * 2**n entries (n=5 here); spatial distances use original Dijkstra.
See docs/heuristic_proof.md for the decomposition and consistency argument.
"""
from collections import deque
from functools import lru_cache
import heapq

import numpy as np

from src.state import DELTAS

NAMES = ("zero", "manhattan", "farthest", "mst", "custom_no_protection", "custom")


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def mst_length(points):
    """Prim's algorithm written here; complete graph with Manhattan edge weights."""
    if len(points) < 2:
        return 0
    remaining = set(range(1, len(points)))
    best = {i: distance(points[0], points[i]) for i in remaining}
    total = 0
    while remaining:
        chosen = min(remaining, key=lambda i: (best[i], i))
        total += best[chosen]
        remaining.remove(chosen)
        for index in remaining:
            best[index] = min(best[index], distance(points[chosen], points[index]))
    return total


def minimum_rough_entries(problem):
    """Reverse 0-1 BFS: entering a rough cell costs 1, other cells cost 0."""
    rules = problem.fragile_rules
    distances = np.full(problem.grid.shape, np.inf)
    if rules is None:
        return distances
    target = problem.delivery_stops[rules.stop_id - 1]
    distances[target] = 0
    queue = deque([target])
    while queue:
        cell = queue.popleft()
        # Reversed edge predecessor -> cell charges terrain at cell.
        if int(problem.grid[cell]) in problem.avoid_terrain:
            continue
        weight = int(int(problem.grid[cell]) in rules.rough_terrain_codes)
        for dr, dc in DELTAS.values():
            previous = (cell[0] + dr, cell[1] + dc)
            if (0 <= previous[0] < problem.grid.shape[0]
                    and 0 <= previous[1] < problem.grid.shape[1]
                    and np.isfinite(problem.entry_costs[previous])):
                candidate = distances[cell] + weight
                if candidate < distances[previous]:
                    distances[previous] = candidate
                    (queue.append if weight else queue.appendleft)(previous)
    return distances


def grid_predecessors(grid):
    """Flatten adjacent free cells once, then reuse them for each reverse search."""
    rows, cols = grid.shape
    free = [terrain >= 0 for terrain in grid.ravel().tolist()]
    result = []
    for index in range(len(free)):
        row, col = divmod(index, cols)
        neighbors = []
        for dr, dc in DELTAS.values():
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols and free[nr * cols + nc]:
                neighbors.append(nr * cols + nc)
        result.append(neighbors)
    return result


def discounted_distances(problem):
    """Distance to each stop after lowering ALL stop entry costs to min cost.

    Removing these premiums permits adding each still-required premium exactly
    once later. Tolls, parcel damage, and delivery order are relaxed here.
    """
    entries = problem.entry_costs.copy()
    for stop in problem.delivery_stops:
        entries[stop] = min(problem.terrain_costs)
    for code in problem.avoid_terrain:
        entries[problem.grid == code] = np.inf
    predecessors = grid_predecessors(problem.grid)
    entry_cost = entries.ravel().tolist()
    cols = entries.shape[1]
    fields = []
    for target in problem.delivery_stops:
        distances = [float("inf")] * entries.size
        target_index = target[0] * cols + target[1]
        distances[target_index] = 0.0
        heap = [(0.0, target_index)]
        while heap:
            cost, cell = heapq.heappop(heap)
            if cost != distances[cell]:
                continue
            candidate = cost + entry_cost[cell]
            for previous in predecessors[cell]:
                if candidate < distances[previous]:
                    distances[previous] = candidate
                    heapq.heappush(heap, (candidate, previous))
        fields.append(np.asarray(distances).reshape(entries.shape))
    return fields


def make_heuristic(problem, name="custom"):
    if name not in NAMES:
        raise ValueError(f"Unknown heuristic {name!r}; choose one of {NAMES}.")
    cheapest = float(min(problem.terrain_costs))
    rough = minimum_rough_entries(problem) if name == "custom" and problem.fragile_rules else None
    fields = discounted_distances(problem) if name in ("custom", "custom_no_protection") else None

    @lru_cache(maxsize=4096)
    def tail_bound(at_stop, remaining):
        if not remaining:
            return 0.0
        position = problem.delivery_stops[at_stop]
        return min(fields[target][position] + tail_bound(target, remaining - {target}) for target in remaining)

    @lru_cache(maxsize=256)
    def remaining_data(delivered):
        points = tuple(p for index, p in enumerate(problem.delivery_stops, 1) if index not in delivered)
        tree = mst_length(points)
        premiums = sum(max(0.0, float(problem.entry_costs[p]) - cheapest) for p in points)
        return points, tree, premiums

    def estimate(state):
        if name == "zero":
            return 0.0
        points, tree, premiums = remaining_data(state.delivered_stops)
        if not points:
            return 0.0
        distances = [distance(state.position, point) for point in points]
        if name == "manhattan":
            return cheapest * min(distances)
        if name == "farthest":
            return cheapest * max(distances)
        if name == "mst":
            return cheapest * (min(distances) + tree)
        remaining = frozenset(i for i in range(len(problem.delivery_stops)) if i + 1 not in state.delivered_stops)
        value = min(fields[target][state.position] + tail_bound(target, remaining - {target})
                    for target in remaining) + premiums
        rules = problem.fragile_rules
        if rough is not None and rules.stop_id not in state.delivered_stops:
            if state.fragile_health == 0:
                return float("inf")
            unprotected_allowed = (state.fragile_health - 1) // rules.damage_per_entry
            required = max(0, rough[state.position] - unprotected_allowed)
            if rules.careful_extra_cost:
                value += required * rules.careful_extra_cost
        return float(value)

    return estimate
