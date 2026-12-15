"""Reduced local interception game and interpretable evaluation features."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.heuristics import distance
from src.state import DELTAS, Action, DeliveryState, Direction

DEFAULT_WEIGHTS = {"deliveries": 100.0, "distance": -3.0, "intercept_margin": 4.0,
                   "mobility": 2.0, "budget": 1.0, "health": 2.0, "travel_cost": -0.25}


@dataclass(frozen=True)
class GameState:
    delivery: DeliveryState
    rival_position: tuple[int, int]
    max_turn: bool = True
    travel_cost: float = 0.0
    round_index: int = 0


class ReducedGame:
    def __init__(self, problem, center, target, radius=3, weights=None, recent_visits=None,
                 move_period=1, progress_bias=True):
        self.problem, self.center, self.target, self.radius = problem, center, target, radius
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.recent_visits = {} if recent_visits is None else recent_visits
        self.move_period = move_period
        self.progress_bias = progress_bias
        if set(self.weights) != set(DEFAULT_WEIGHTS) or not all(np.isfinite(v) for v in self.weights.values()):
            raise ValueError("Evaluation requires all seven finite feature weights.")

    def in_window(self, position):
        return max(abs(position[0] - self.center[0]), abs(position[1] - self.center[1])) <= self.radius

    def is_terminal(self, state):
        return (state.delivery.position == state.rival_position or self.problem.is_failure(state.delivery)
                or self.problem.is_goal(state.delivery))

    def moves(self, state):
        if self.is_terminal(state):
            return []
        if state.max_turn:
            return [t.action for t in self.problem.successors(state.delivery)
                    if self.in_window(t.next_state.position)] + [None]
        if (state.round_index + 1) % self.move_period:
            return [None]
        return [direction for direction in Direction
                if self.rival_destination(state.rival_position, direction) is not None] + [None]

    def rival_destination(self, position, direction):
        dr, dc = DELTAS[direction]
        candidate = (position[0] + dr, position[1] + dc)
        if (self.in_window(candidate) and 0 <= candidate[0] < self.problem.grid.shape[0]
                and 0 <= candidate[1] < self.problem.grid.shape[1]
                and np.isfinite(self.problem.entry_costs[candidate])):
            return candidate
        return None

    def apply(self, state, move):
        if move is None:
            return GameState(state.delivery, state.rival_position, not state.max_turn,
                             state.travel_cost, state.round_index + int(not state.max_turn))
        if state.max_turn:
            transition = self.problem.transition(state.delivery, move)
            if transition is None or not self.in_window(transition.next_state.position):
                raise ValueError("Illegal MAX move.")
            return GameState(transition.next_state, state.rival_position, False,
                             state.travel_cost + transition.movement_cost, state.round_index)
        if (state.round_index + 1) % self.move_period:
            raise ValueError("The rival waits during this turn.")
        destination = self.rival_destination(state.rival_position, move)
        if destination is None:
            raise ValueError("Illegal MIN move.")
        return GameState(state.delivery, destination, True, state.travel_cost, state.round_index + 1)

    def features(self, state):
        delivery = state.delivery
        remaining = [p for i, p in enumerate(self.problem.delivery_stops, 1) if i not in delivery.delivered_stops]
        nearest = min((distance(delivery.position, stop) for stop in remaining), default=0)
        progress_distance = nearest
        if self.progress_bias:
            progress_distance += (0.5 * distance(delivery.position, self.target)
                                  + 3 * self.recent_visits.get(delivery.position, 0))
        mobility = len({t.next_state.position for t in self.problem.successors(delivery)}) / 4
        return {
            "deliveries": len(delivery.delivered_stops), "distance": progress_distance,
            "intercept_margin": distance(state.rival_position, self.target) - distance(delivery.position, self.target),
            "mobility": mobility,
            "budget": delivery.remaining_budget / max(1, self.problem.toll_rules.initial_budget),
            "health": 1.0 if self.problem.fragile_rules is None else delivery.fragile_health / self.problem.fragile_rules.initial_health,
            "travel_cost": state.travel_cost,
        }

    def evaluate(self, state):
        if state.delivery.position == state.rival_position or self.problem.is_failure(state.delivery):
            return -10000.0
        if self.problem.is_goal(state.delivery):
            return 10000.0
        return sum(self.weights[name] * value for name, value in self.features(state).items())

    def order_moves(self, state, moves):
        # Delivery progress, interception margin, resources, and entry cost all
        # influence ordering. Stable sort preserves deterministic ties.
        return sorted(moves, key=lambda move: self.evaluate(self.apply(state, move)), reverse=state.max_turn)


def interceptor_move(problem, position, target):
    """Move toward a future route waypoint, not toward the agent's current cell."""
    queue = deque([(position, position)])
    seen = {position}
    closest, selected = distance(position, target), position
    while queue:
        cell, first_move = queue.popleft()
        gap = distance(cell, target)
        if gap == 0:
            return first_move
        if gap < closest:
            closest, selected = gap, first_move
        for dr, dc in DELTAS.values():
            neighbor = (cell[0] + dr, cell[1] + dc)
            if (neighbor not in seen and 0 <= neighbor[0] < problem.grid.shape[0]
                    and 0 <= neighbor[1] < problem.grid.shape[1] and problem.grid[neighbor] >= 0):
                seen.add(neighbor)
                queue.append((neighbor, neighbor if cell == position else first_move))
    return selected
