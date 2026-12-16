"""Deterministic world transitions and the unified delivery problem.

This is the deterministic transition model. Fog planners receive a separate
optimistic problem made only from observed cells (src.observation).
"""

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from src.branding import team_stamp
from src.state import Action, DELTAS, DeliveryState, Direction, Position, Transition, validate_position
from src.twists import FragileRules, TollRules
from src.world import ROOT, cost_map_numpy, load_instance, validate_grid, validate_terrain_costs


@dataclass(frozen=True, slots=True, eq=False)
class DeliveryProblem:
    grid: np.ndarray
    terrain_costs: np.ndarray
    start: Position
    delivery_stops: tuple[Position, ...]
    toll_rules: TollRules = field(default_factory=TollRules)
    fragile_rules: FragileRules | None = None
    first_stop: int | None = None
    avoid_terrain: frozenset[int] = frozenset()
    # Optional per-cell factor (>= 1) on entry costs, e.g. the Task 3
    # risk-aware cost c * (1 + lambda * P(delay | cell)).
    cell_multiplier: np.ndarray | None = None
    entry_costs: np.ndarray = field(init=False, repr=False)
    _stop_ids: dict[Position, int] = field(init=False, repr=False)
    _toll_fees: dict[Position, int] = field(init=False, repr=False)
    _all_stops: frozenset[int] = field(init=False, repr=False)

    def __post_init__(self):
        validate_grid(self.grid)
        grid = self.grid.copy()
        costs = validate_terrain_costs(self.terrain_costs).copy()
        entries = cost_map_numpy(grid, costs)
        if self.cell_multiplier is not None:
            factor = np.asarray(self.cell_multiplier, dtype=float)
            if factor.shape != grid.shape or not np.all(np.isfinite(factor)) or np.any(factor < 1):
                raise ValueError("cell_multiplier must match the grid and be finite and >= 1.")
            entries = entries * factor
        for array in (grid, costs, entries):
            array.setflags(write=False)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "terrain_costs", costs)
        object.__setattr__(self, "entry_costs", entries)
        if not isinstance(self.delivery_stops, tuple) or not self.delivery_stops:
            raise ValueError("delivery_stops must be a nonempty tuple of positions.")
        self._check_position(self.start)
        for position in self.delivery_stops:
            self._check_position(position)
        if len(set(self.delivery_stops)) != len(self.delivery_stops):
            raise ValueError("Delivery stops must be distinct.")
        if not isinstance(self.toll_rules, TollRules):
            raise ValueError("toll_rules must be a TollRules object.")
        for gate in self.toll_rules.gates:
            self._check_position(gate.position)
        if self.fragile_rules is not None:
            if not isinstance(self.fragile_rules, FragileRules):
                raise ValueError("fragile_rules must be None or a FragileRules object.")
            if self.fragile_rules.stop_id > len(self.delivery_stops):
                raise ValueError("The fragile parcel's stop ID is not in this instance.")
        if self.first_stop is not None and (type(self.first_stop) is not int
                or self.first_stop not in range(1, len(self.delivery_stops) + 1)):
            raise ValueError("first_stop is not a valid delivery stop ID.")
        if not isinstance(self.avoid_terrain, frozenset) or any(
                type(code) is not int or code not in range(4) for code in self.avoid_terrain):
            raise ValueError("avoid_terrain must contain valid terrain codes.")
        object.__setattr__(self, "_stop_ids", {
            position: number for number, position in enumerate(self.delivery_stops, 1)
        })
        object.__setattr__(self, "_toll_fees", {
            gate.position: gate.fee for gate in self.toll_rules.gates
        })
        object.__setattr__(self, "_all_stops", frozenset(self._stop_ids.values()))

    @classmethod
    def from_instance(cls, config_path=ROOT / "instance.json", *, toll_rules=None, fragile_rules=None):
        instance, grid, costs = load_instance(config_path)
        return cls(
            grid, costs, tuple(instance["start"]),
            tuple(tuple(stop) for stop in instance["delivery_stops"]),
            TollRules() if toll_rules is None else toll_rules, fragile_rules,
        )

    def _check_position(self, position: Position) -> None:
        validate_position(position)
        row, col = position
        if not (0 <= row < self.grid.shape[0] and 0 <= col < self.grid.shape[1]):
            raise ValueError(f"Position is outside the grid: {position}.")
        if not np.isfinite(self.entry_costs[position]):
            raise ValueError(f"Position is blocked: {position}.")

    def validate_state(self, state: DeliveryState) -> None:
        if not isinstance(state, DeliveryState):
            raise ValueError("Expected a DeliveryState.")
        self._check_position(state.position)
        if not state.delivered_stops <= self._all_stops:
            raise ValueError("State contains an unknown delivered stop ID.")
        if state.remaining_budget > self.toll_rules.initial_budget:
            raise ValueError("State budget exceeds the starting budget.")
        rules = self.fragile_rules
        if rules is None:
            if state.fragile_health is not None:
                raise ValueError("Parcel health requires explicit fragile rules.")
        elif state.fragile_health is None or state.fragile_health > rules.initial_health:
            raise ValueError("Parcel health is missing or exceeds its initial value.")
        elif state.fragile_health == 0 and rules.stop_id in state.delivered_stops:
            raise ValueError("A broken fragile parcel cannot count as delivered.")

    def initial_state(self) -> DeliveryState:
        """No start-cell terrain cost, toll, or damage is charged."""
        start_stop = self._stop_ids.get(self.start)
        if self.first_stop is not None and start_stop != self.first_stop:
            start_stop = None
        delivered = frozenset() if start_stop is None else frozenset({start_stop})
        return DeliveryState(
            self.start, delivered, self.toll_rules.initial_budget,
            None if self.fragile_rules is None else self.fragile_rules.initial_health,
        )

    def is_failure(self, state: DeliveryState) -> bool:
        self.validate_state(state)
        return self.fragile_rules is not None and state.fragile_health == 0

    def is_goal(self, state: DeliveryState) -> bool:
        self.validate_state(state)
        return state.delivered_stops == self._all_stops and state.fragile_health != 0

    def transition(self, state: DeliveryState, action: Action) -> Transition | None:
        """Return an executed outcome, or None for an illegal action.

        Normal entry onto rough terrain can break a parcel. That outcome is
        represented as a terminal failure so a later simulator can report it.
        Damage occurs before delivery, including at the fragile destination.
        """
        self.validate_state(state)
        if not isinstance(action, Action):
            raise ValueError("Expected an Action.")
        return self._transition(state, action)

    def _transition(self, state, action):
        """Internal fast path: the public entry points already validate state."""
        if state.delivered_stops == self._all_stops or state.fragile_health == 0:
            return None
        rules = self.fragile_rules
        carrying_fragile = rules is not None and rules.stop_id not in state.delivered_stops
        if action.careful and not carrying_fragile:
            return None
        dr, dc = DELTAS[action.direction]
        destination = (state.position[0] + dr, state.position[1] + dc)
        row, col = destination
        if not (0 <= row < self.grid.shape[0] and 0 <= col < self.grid.shape[1]):
            return None
        terrain_cost = float(self.entry_costs[destination])
        if not np.isfinite(terrain_cost):
            return None
        if int(self.grid[destination]) in self.avoid_terrain:
            return None
        toll = self._toll_fees.get(destination, 0)
        if toll > state.remaining_budget:
            return None

        health = state.fragile_health
        protection_cost = 0.0
        if carrying_fragile:
            if action.careful:
                protection_cost = float(rules.careful_extra_cost)
            elif int(self.grid[destination]) in rules.rough_terrain_codes:
                health = max(0, health - rules.damage_per_entry)
        delivered = state.delivered_stops
        stop_id = self._stop_ids.get(destination)
        if self.first_stop is not None and self.first_stop not in delivered and stop_id != self.first_stop:
            stop_id = None
        if stop_id is not None:
            if rules is None or stop_id != rules.stop_id or health > 0:
                delivered = delivered | frozenset({stop_id})
        next_state = DeliveryState(destination, delivered, state.remaining_budget - toll, health)
        return Transition(action, next_state, terrain_cost, protection_cost, toll)

    def successors(self, state: DeliveryState) -> list[Transition]:
        """UP, DOWN, LEFT, RIGHT; normal then careful when carrying fragile.

        Terminal failures have no successors. A future search may also prune
        generated outcomes for which is_failure(next_state) is true.
        """
        self.validate_state(state)
        carrying_fragile = (self.fragile_rules is not None
                            and self.fragile_rules.stop_id not in state.delivered_stops)
        modes = (False, True) if carrying_fragile else (False,)
        outcomes = []
        for direction in Direction:
            for careful in modes:
                outcome = self._transition(state, Action(direction, careful))
                if outcome is not None:
                    outcomes.append(outcome)
        return outcomes


def state_record(state: DeliveryState) -> dict:
    result = asdict(state)
    result["delivered_stops"] = sorted(state.delivered_stops)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "instance.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/logs/movement_demo.json")
    args = parser.parse_args(argv)
    identity = team_stamp()
    print(identity)
    print("DETERMINISTIC FULL-INFORMATION BASELINE: no fog, toll gates, fragile rules, or rival active")
    problem = DeliveryProblem.from_instance(args.config)
    start = problem.initial_state()
    print("Initial state:", state_record(start))
    outcomes = []
    for outcome in problem.successors(start):
        print(f"{outcome.action.direction.value}: {outcome.next_state.position}, "
              f"movement cost={outcome.movement_cost:g}, toll={outcome.toll_paid}")
        outcomes.append({
            "action": outcome.action.direction.value,
            "next_state": state_record(outcome.next_state),
            "movement_cost": outcome.movement_cost, "toll_paid": outcome.toll_paid,
        })
    report = {
        "team_stamp": identity, "mode": "deterministic_full_information_baseline",
        "initial_state": state_record(start), "legal_first_moves": outcomes,
        "note": "Twist mechanisms are tested separately using configurable proposal fixtures.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved movement demo:", args.output)


if __name__ == "__main__":
    main()
