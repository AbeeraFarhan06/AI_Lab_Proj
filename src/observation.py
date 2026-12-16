"""Fog sensing with an explicit unknown code; planners never receive hidden cells."""
from dataclasses import dataclass

import numpy as np

from src.delivery import DeliveryProblem

UNKNOWN = -2


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    known_grid: np.ndarray
    visible: np.ndarray
    newly_revealed: tuple[tuple[int, int], ...]


def observe(true_grid, position, previous=None, radius=2, geometry="manhattan"):
    if type(radius) is not int or radius < 0 or geometry not in ("manhattan", "chebyshev"):
        raise ValueError("Invalid observation radius or geometry.")
    rows, cols = np.indices(true_grid.shape)
    dr, dc = abs(rows - position[0]), abs(cols - position[1])
    visible = dr + dc <= radius if geometry == "manhattan" else np.maximum(dr, dc) <= radius
    known = np.full(true_grid.shape, UNKNOWN, dtype=int) if previous is None else previous.known_grid.copy()
    if known.shape != true_grid.shape:
        raise ValueError("Knowledge grid shape does not match the world.")
    newly = tuple(tuple(map(int, p)) for p in np.argwhere(visible & (known == UNKNOWN)))
    known[visible] = true_grid[visible]
    known.setflags(write=False)
    visible.setflags(write=False)
    return Observation(known, visible, newly)


def planning_problem(observation, terrain_costs, position, stops, toll_rules, fragile_rules,
                     first_stop=None, avoid_terrain=frozenset(), cell_multiplier=None):
    """Optimistically replace unknown cells; only observations enter this function.

    Unknown cells are assumed to be the cheapest allowed non-rough terrain.
    For this instance that is road. Public stop coordinates and toll schedules
    are assumed known. This is provisional planning, not a guaranteed route.
    """
    rough = frozenset() if fragile_rules is None else fragile_rules.rough_terrain_codes
    candidates = [code for code in range(4) if code not in avoid_terrain and code not in rough]
    if not candidates:
        candidates = [code for code in range(4) if code not in avoid_terrain]
    if not candidates:
        raise ValueError("At least one terrain type must be allowed.")
    optimistic_code = min(candidates, key=lambda code: terrain_costs[code])
    grid = np.where(observation.known_grid == UNKNOWN, optimistic_code, observation.known_grid)
    return DeliveryProblem(grid, terrain_costs, position, stops, toll_rules, fragile_rules,
                           first_stop, avoid_terrain, cell_multiplier)
