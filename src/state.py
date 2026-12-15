"""Immutable delivery state and four-direction actions shared by future planners.

Stop IDs are 1-based: P1 is 1, P2 is 2, and so on. Path cost is kept outside
the state by the planner; budget and parcel health affect future legal outcomes.
"""

from dataclasses import dataclass
from enum import Enum

Position = tuple[int, int]


def validate_position(position: Position) -> None:
    if (not isinstance(position, tuple) or len(position) != 2
            or any(type(value) is not int for value in position)):
        raise ValueError("Position must be a (row, column) tuple of integers.")


class Direction(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


DELTAS = {
    Direction.UP: (-1, 0),
    Direction.DOWN: (1, 0),
    Direction.LEFT: (0, -1),
    Direction.RIGHT: (0, 1),
}


@dataclass(frozen=True, slots=True)
class Action:
    direction: Direction
    careful: bool = False

    def __post_init__(self):
        if not isinstance(self.direction, Direction) or type(self.careful) is not bool:
            raise ValueError("Action needs a Direction and a boolean careful flag.")


@dataclass(frozen=True, slots=True)
class DeliveryState:
    position: Position
    delivered_stops: frozenset[int]
    remaining_budget: int
    fragile_health: int | None = None

    def __post_init__(self):
        validate_position(self.position)
        if (not isinstance(self.delivered_stops, frozenset)
                or any(type(stop) is not int or stop < 1 for stop in self.delivered_stops)):
            raise ValueError("delivered_stops must be a frozenset of positive stop IDs.")
        if type(self.remaining_budget) is not int or self.remaining_budget < 0:
            raise ValueError("remaining_budget must be a nonnegative integer.")
        if self.fragile_health is not None and (
                type(self.fragile_health) is not int or self.fragile_health < 0):
            raise ValueError("fragile_health must be None or a nonnegative integer.")


@dataclass(frozen=True, slots=True)
class Transition:
    action: Action
    next_state: DeliveryState
    terrain_cost: float
    protection_cost: float
    toll_paid: int

    @property
    def movement_cost(self) -> float:
        """Optimization cost; tolls are a separate feasibility resource."""
        return self.terrain_cost + self.protection_cost
