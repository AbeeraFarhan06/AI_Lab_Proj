"""Task 3 step 3: risk-aware road costs from the Bayesian network.

Each cell gets its own delay probability from exact inference on the network,
using what is observed that day: weather, rush hour, a sensor outage, and
whether a public event is going on in the cell's area. Congestion is left
unobserved, so the network fills it in (inference with missing information).

The planner then uses the brief's cost  c' = c * (1 + lambda * P(delay | cell)),
with lambda = ``risk_factor`` (1.91 for our instance).

Named areas of the delivery district (rows 0-12 / cols 0-17, where the depot
and all five stops lie) let the dispatcher answer "is the east corridor risky?".
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.bayesian_network import CONGESTION, DELIVERY_DELAY, RUSH_HOUR, WEATHER, exact_probability

# (row_start, row_end, col_start, col_end), inclusive.
AREAS = {
    "north": (0, 3, 0, 17),      # top corridor past stops 1, 2 and 3
    "east": (2, 9, 14, 16),      # the north-south corridor at column 15
    "centre": (4, 8, 5, 12),
    "south": (8, 12, 0, 12),     # band of stops 4 and 5
    "west": (0, 12, 0, 4),       # depot and stop 1
}
LOCAL_TRAFFIC_WAIT = 0.35        # wait probability inside a public-event area


def area_mask(shape, area):
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; choose from {', '.join(AREAS)}.")
    r0, r1, c0, c1 = AREAS[area]
    mask = np.zeros(shape, dtype=bool)
    mask[r0:r1 + 1, c0:c1 + 1] = True
    return mask


def event_cause(model):
    """The extra cause that acts on congestion in one area (public event/roadworks)."""
    from src.bayesian_network import cause_role
    return next((cause for cause in model.causes if cause_role(cause) == CONGESTION), None)


def vehicle_cause(model):
    from src.bayesian_network import cause_role
    return next((cause for cause in model.causes if cause_role(cause) == DELIVERY_DELAY), None)


def day_evidence(model, weather=False, rush_hour=False, vehicle_issue=False):
    """Network-wide evidence for one day (congestion left unobserved)."""
    evidence = {WEATHER: bool(weather), RUSH_HOUR: bool(rush_hour)}
    cause = vehicle_cause(model)
    if cause is not None:
        evidence[cause] = bool(vehicle_issue)
    return evidence


def _key(evidence):
    return tuple(sorted(evidence.items()))


@lru_cache(maxsize=256)
def _cached_probability(model_id, evidence_key):
    return exact_probability(_MODELS[model_id], DELIVERY_DELAY, dict(evidence_key), True)


_MODELS = {}


def delay_probability(model, evidence):
    _MODELS[id(model)] = model
    return _cached_probability(id(model), _key(evidence))


def cell_delay_probabilities(model, shape, evidence, event_area=None):
    """P(delay | evidence, public event here or not) for every cell."""
    cause = event_cause(model)
    outside = dict(evidence)
    inside = dict(evidence)
    if cause is not None:
        outside[cause] = False
        inside[cause] = True
    probabilities = np.full(shape, delay_probability(model, outside), dtype=float)
    if event_area is not None and cause is not None:
        probabilities[area_mask(shape, event_area)] = delay_probability(model, inside)
    return probabilities


def risk_multiplier(model, shape, evidence, risk_factor, event_area=None):
    """1 + lambda * P(delay | cell): the factor on each cell's entry cost."""
    return 1.0 + float(risk_factor) * cell_delay_probabilities(model, shape, evidence, event_area)


def local_traffic_map(shape, event_area=None):
    """Simulator side: vehicles inside the event area wait more often."""
    traffic = np.zeros(shape, dtype=float)
    if event_area is not None:
        traffic[area_mask(shape, event_area)] = LOCAL_TRAFFIC_WAIT
    return traffic


def area_risk(model, area, evidence, shape=(28, 28), event_area=None):
    """Mean delay probability over an area's cells."""
    probabilities = cell_delay_probabilities(model, shape, evidence, event_area)
    return float(probabilities[area_mask(shape, area)].mean())
