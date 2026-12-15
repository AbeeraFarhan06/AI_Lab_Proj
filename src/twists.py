"""Configurable toll and fragile-parcel rules; no invented scenario defaults.

The generator supplies twist names, not these parameters. Supplying FragileRules
explicitly enables the prototype. Tests use clearly labelled proposal fixtures.
"""

from dataclasses import dataclass
from math import isfinite

from src.state import Position, validate_position


@dataclass(frozen=True, slots=True)
class TollGate:
    position: Position
    fee: int

    def __post_init__(self):
        validate_position(self.position)
        if type(self.fee) is not int or self.fee < 0:
            raise ValueError("Toll fee must be a nonnegative integer.")


@dataclass(frozen=True, slots=True)
class TollRules:
    initial_budget: int = 0
    gates: tuple[TollGate, ...] = ()

    def __post_init__(self):
        if type(self.initial_budget) is not int or self.initial_budget < 0:
            raise ValueError("Initial toll budget must be a nonnegative integer.")
        if not isinstance(self.gates, tuple) or not all(isinstance(gate, TollGate) for gate in self.gates):
            raise ValueError("Toll gates must be a tuple of TollGate objects.")
        if len({gate.position for gate in self.gates}) != len(self.gates):
            raise ValueError("Toll gate locations must be distinct.")


@dataclass(frozen=True, slots=True)
class FragileRules:
    stop_id: int
    initial_health: int
    rough_terrain_codes: frozenset[int]
    damage_per_entry: int
    careful_extra_cost: float

    def __post_init__(self):
        for name in ("stop_id", "initial_health", "damage_per_entry"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if (not isinstance(self.rough_terrain_codes, frozenset)
                or any(type(code) is not int or code not in range(4)
                       for code in self.rough_terrain_codes)):
            raise ValueError("Rough terrain codes must be a frozenset drawn from 0, 1, 2, 3.")
        if (isinstance(self.careful_extra_cost, bool)
                or not isinstance(self.careful_extra_cost, (int, float))
                or not isfinite(self.careful_extra_cost) or self.careful_extra_cost < 0):
            raise ValueError("Careful movement cost must be finite and nonnegative.")
