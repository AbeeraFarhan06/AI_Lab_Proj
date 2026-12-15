"""CMS-seeded controlled scenarios; the instructor files are never overwritten."""
from collections import deque
from dataclasses import replace
import random

import numpy as np

from src.config import make_problem, team_seed
from src.delivery import DeliveryProblem
from src.state import DELTAS
from src.twists import FragileRules, TollGate, TollRules


def connected_cells(grid, start):
    seen, queue = {start}, deque([start])
    while queue:
        row, col = queue.popleft()
        for dr, dc in DELTAS.values():
            p = (row + dr, col + dc)
            if (0 <= p[0] < grid.shape[0] and 0 <= p[1] < grid.shape[1]
                    and grid[p] >= 0 and p not in seen):
                seen.add(p)
                queue.append(p)
    return sorted(seen)


def reduced_scenario(index, size=5):
    """A connected crop of the actual terrain with three sampled delivery stops."""
    seed = team_seed() + index
    rng = random.Random(seed)
    base = make_problem()
    for _ in range(1000):
        origin = (rng.randrange(base.grid.shape[0] - size + 1), rng.randrange(base.grid.shape[1] - size + 1))
        grid = base.grid[origin[0]:origin[0] + size, origin[1]:origin[1] + size].copy()
        free = [tuple(map(int, cell)) for cell in np.argwhere(grid >= 0)]
        if not free:
            continue
        component = connected_cells(grid, rng.choice(free))
        if len(component) < 8:
            continue
        start, *stops = rng.sample(component, 4)
        gate = rng.choice([cell for cell in component if cell not in [start, *stops]])
        problem = DeliveryProblem(grid, base.terrain_costs, start, tuple(stops),
                                  TollRules(8, (TollGate(gate, 2),)),
                                  FragileRules(2, rng.choice([1, 2, 3]), frozenset({2, 3}), 1, 3))
        return problem, {"index": index, "seed": seed, "kind": "connected_crop_of_base_grid",
                         "base_instance_id": "ba0a4959", "crop_origin": origin, "grid": grid.tolist(),
                         "start": start, "stops": stops, "toll_gate": gate, "budget": 8,
                         "fragile_health": problem.fragile_rules.initial_health}
    raise RuntimeError("Could not construct a connected scenario.")


def full_scenario(index):
    """Same 28x28 city and five stops, with a seeded depot/budget/health variant."""
    seed = team_seed() + 10000 + index
    rng = random.Random(seed)
    base = make_problem()
    start = rng.choice([p for p in connected_cells(base.grid, base.start) if p not in base.delivery_stops])
    problem = replace(base, start=start, toll_rules=replace(base.toll_rules, initial_budget=rng.randint(10, 16)),
                      fragile_rules=replace(base.fragile_rules, initial_health=rng.choice([2, 3, 4])))
    return problem, {"index": index, "seed": seed, "kind": "full_base_grid_variant",
                     "start": start, "budget": problem.toll_rules.initial_budget,
                     "fragile_health": problem.fragile_rules.initial_health}
