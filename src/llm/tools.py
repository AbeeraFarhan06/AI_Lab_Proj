"""The four control-tower tools the LLM dispatcher may call.

plan_route   route from the depot through chosen stops with the OEL A*
             planner; risk-aware costs (Task 3) on by default
simulate     run whole control-tower days (Task 4 loop) for C0, C1 or C2
reschedule   solve today's parcel schedule with the CSP (Task 2), optionally
             after a disruption from a given slot
query_risk   exact Bayesian query (Task 3), optionally for a named area

Each tool checks its own arguments again and returns a dict with
``success``; the dispatcher validates arguments before calling.
"""

from __future__ import annotations

import json
from functools import lru_cache

from src.project_instance import PROJECT_SETTINGS_PATH

with PROJECT_SETTINGS_PATH.open(encoding="utf-8") as _settings_file:
    _SETTINGS = json.load(_settings_file)
RISK_CAUSES = tuple(_SETTINGS["project"]["risk"]["additional_causes"])
STOP_IDS = (1, 2, 3, 4, 5)
CONFIGURATIONS = ("C0", "C1", "C2")
EVENTS = ("none", "rival_swarm", "depot_outage", "vehicle_breakdown")
SLOTS = _SETTINGS["project"]["schedule"]["time_slots"]
VEHICLES = _SETTINGS["project"]["fleet"]["vehicle_count"]
DEFAULT_SEED = 458060


@lru_cache(maxsize=2)
def _tower(rival_enabled=True):
    from src.project_control import ControlTower
    return ControlTower(rival_enabled)


def _areas():
    from src.risk_map import AREAS
    return tuple(AREAS)


def _conditions(weather=False, rush_hour=False, event_area=None, vehicle_issue=False):
    return {"weather": bool(weather), "rush_hour": bool(rush_hour),
            "vehicle_issue": bool(vehicle_issue), "event_area": event_area}


# ---------------------------------------------------------------- plan_route
def plan_route(stops=None, first_stop=None, risk_aware=True, event_area=None,
               weather=False, rush_hour=False):
    """Plan depot -> stops with A* (custom heuristic)."""
    from src.delivery import DeliveryProblem
    from src.risk_map import risk_multiplier
    from src.search import plan_route as search

    stops = list(STOP_IDS) if stops is None else sorted(set(stops))
    if not stops or any(stop not in STOP_IDS for stop in stops):
        return {"success": False, "error": "stops must be stop IDs from 1 to 5."}
    if first_stop is not None and first_stop not in stops:
        stops = sorted(set(stops) | {first_stop})
    tower = _tower()
    cells = tuple(tower.stops[stop - 1] for stop in stops)
    local_first = None if first_stop is None else stops.index(first_stop) + 1
    conditions = _conditions(weather, rush_hour, event_area)
    multiplier = (risk_multiplier(tower.model, tower.grid.shape, tower.evidence(conditions),
                                  tower.risk_factor, event_area) if risk_aware else None)
    problem = DeliveryProblem(tower.grid, tower.terrain, tower.depot, cells,
                              first_stop=local_first, cell_multiplier=multiplier)
    plain = DeliveryProblem(tower.grid, tower.terrain, tower.depot, cells, first_stop=local_first)
    route = search(problem, algorithm="astar", heuristic="custom")
    baseline = search(plain, algorithm="astar", heuristic="custom")
    positions = [state.position for state in route.states]
    order = []
    for state in route.states:
        for local in state.delivered_stops:
            stop = stops[local - 1]
            if stop not in order:
                order.append(stop)
    return {
        "success": route.status == "success",
        "status": route.status,
        "stops": stops, "first_stop": first_stop, "visit_order": order,
        "risk_aware": bool(risk_aware), "conditions": conditions,
        "planner_cost": route.total_cost,
        "travel_cost": float(sum(plain.entry_costs[cell] for cell in positions[1:])),
        "plain_route_cost": baseline.total_cost,
        "route_changed_by_risk": positions != [state.position for state in baseline.states],
        "moves": len(positions) - 1, "nodes_expanded": route.nodes_expanded,
        "positions": [list(cell) for cell in positions],
    }


# ------------------------------------------------------------------ simulate
def simulate(configuration="C2", days=1, seed=DEFAULT_SEED, rival=True):
    """Run ``days`` simulated control-tower days for one configuration."""
    from src.project_control import run_day

    if configuration not in CONFIGURATIONS:
        return {"success": False, "error": "configuration must be C0, C1 or C2."}
    if type(days) is not int or not 1 <= days <= 10:
        return {"success": False, "error": "days must be from 1 to 10."}
    tower = _tower(bool(rival))
    rows = [run_day(configuration, seed + day, tower) for day in range(days)]
    total = sum(row["parcels_total"] for row in rows)
    on_time = sum(row["parcels_on_time"] for row in rows)
    return {
        "success": True,
        "configuration": configuration, "days": days, "seed": seed, "rival": bool(rival),
        "parcels_total": total, "parcels_on_time": on_time,
        "on_time_rate": on_time / total if total else 0.0,
        "route_cost": sum(row["route_cost"] for row in rows),
        "rival_interceptions": sum(row["rival_interceptions"] for row in rows),
        "reschedules": sum(row["reschedules"] for row in rows),
        "days_detail": [{key: row[key] for key in (
            "day", "weather", "rush_hour", "event_area", "vehicle_issue", "parcels_on_time",
            "parcels_total", "route_cost", "rival_interceptions", "reschedules", "repairs",
            "disruptions")} for row in rows],
    }


# ---------------------------------------------------------------- reschedule
def reschedule(algorithm="backtracking", event="none", slot=0, vehicle=0,
               seed=DEFAULT_SEED, max_steps=5000):
    """Schedule today's undelivered parcels from ``slot`` after ``event``."""
    from src.scheduling import count_violations, solve_backtracking, solve_min_conflicts

    if algorithm not in ("backtracking", "min_conflicts"):
        return {"success": False, "error": "algorithm must be backtracking or min_conflicts."}
    if event not in EVENTS:
        return {"success": False, "error": f"event must be one of {', '.join(EVENTS)}."}
    if type(slot) is not int or not 0 <= slot < SLOTS:
        return {"success": False, "error": f"slot must be from 0 to {SLOTS - 1}."}
    if type(vehicle) is not int or not 0 <= vehicle < VEHICLES:
        return {"success": False, "error": f"vehicle must be from 0 to {VEHICLES - 1}."}
    tower = _tower()
    closed, unavailable = set(), set()
    outage = next((int(e["target"]) for e in tower.project["disruptions"]
                   if e["type"] == "depot_outage"), 1)
    if event == "depot_outage":
        closed = set(range(slot, min(SLOTS, slot + outage)))
    elif event == "vehicle_breakdown":
        unavailable = {(f"V{vehicle}", later) for later in range(slot, SLOTS)}
    # Parcels whose window closed before ``slot`` are treated as delivered.
    parcels = [parcel for parcel in tower.day_parcels(seed) if parcel.latest_slot >= slot]
    from dataclasses import replace
    parcels = [replace(p, earliest_slot=max(p.earliest_slot, slot)) for p in parcels]
    problem = tower.csp(parcels, first_slot=slot, closed=closed, unavailable=unavailable)
    # Parcels left with no legal value (e.g. their window lies only in the
    # closed slot) cannot go on time; schedule the rest and report them.
    deferred = [p.parcel_id for p in parcels if not problem.domain(p)]
    parcels = [p for p in parcels if p.parcel_id not in deferred]
    problem = tower.csp(parcels, first_slot=slot, closed=closed, unavailable=unavailable)
    if algorithm == "backtracking":
        result = solve_backtracking(problem, time_limit=30)
    else:
        result = solve_min_conflicts(problem, max_steps=max_steps, seed=seed)
    trips = {}
    for key, (vehicle_id, assigned) in result.get("assignment", {}).items():
        trips.setdefault((assigned, vehicle_id), 0)
        trips[(assigned, vehicle_id)] += 1
    return {
        "success": result["success"], "algorithm": algorithm, "event": event, "from_slot": slot,
        "vehicle": f"V{vehicle}" if event == "vehicle_breakdown" else None,
        "parcels": len(parcels) + len(deferred),
        "assignment_count": len(result.get("assignment", {})),
        "expected_parcel_count": len(parcels),
        "deferred": deferred,
        "trips": len(trips), "assignments_tried": result.get("assignments_tried"),
        "runtime_seconds": result.get("runtime_seconds"),
        "violations": count_violations(problem, result["assignment"]) if result["success"]
        else result.get("violations"),
        "trips_by_slot": [{"slot": s, "vehicle_id": v, "parcels": n}
                          for (s, v), n in sorted(trips.items())],
    }


# ---------------------------------------------------------------- query_risk
def query_risk(variable="delivery_delay", evidence=None, area=None, event_value=True):
    """Exact P(variable | evidence) from the trained network; with ``area``,
    the delay risk of that area with and without a public event there."""
    from src.bayesian_network import exact_probability, load_fitted_model
    from src.risk_map import AREAS, delay_probability, event_cause

    try:
        model = load_fitted_model()
        evidence = dict(evidence or {})
        if variable not in model.variables:
            return {"success": False, "error": f"Unknown risk variable: {variable}"}
        if area is not None and area not in AREAS:
            return {"success": False, "error": f"Unknown area: {area}"}
        probability = exact_probability(model, variable, evidence, event_value)
        result = {"success": True, "variable": variable, "evidence": evidence,
                  "probability": probability, "percentage": round(probability * 100, 2),
                  "model_sample_count": model.sample_count, "area": area}
        if area is not None:
            cause = event_cause(model)
            base = {key: value for key, value in evidence.items() if key != cause}
            result["area_risk"] = {
                "without_event": delay_probability(model, {**base, cause: False}),
                "with_public_event": delay_probability(model, {**base, cause: True}),
                "cells": AREAS[area],
            }
        return result
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return {"success": False, "error": str(exc)}


TOOL_FUNCTIONS = {"plan_route": plan_route, "simulate": simulate,
                  "reschedule": reschedule, "query_risk": query_risk}

# Short descriptions given to the LLM (also the dispatcher's tool list).
TOOL_DESCRIPTIONS = {
    "plan_route": ("Plan one vehicle's route from the depot through delivery stops. "
                   "Arguments: stops (list of stop IDs 1-5, default all), first_stop (stop ID to "
                   "visit first), risk_aware (bool, default true), event_area (area with a public "
                   "event), weather (bool, bad weather), rush_hour (bool)."),
    "simulate": ("Run whole simulated delivery days of the control tower and report on-time "
                 "deliveries, route cost and rival interceptions. Arguments: configuration "
                 "(C0 planner only, C1 with CSP scheduling, C2 with risk-aware costs; default C2), "
                 "days (1-10, default 1), seed (int), rival (bool, default true)."),
    "reschedule": ("Recompute today's parcel schedule (vehicle and time slot for every parcel), "
                   "for example after a disruption. Arguments: algorithm (backtracking or "
                   "min_conflicts), event (none, rival_swarm, depot_outage, vehicle_breakdown), "
                   "slot (0-11, when it happens), vehicle (0-4, the broken vehicle), seed, max_steps."),
    "query_risk": ("Probability from the Bayesian delay network. Arguments: variable (default "
                   "delivery_delay; or weather, rush_hour, congestion, "
                   + ", ".join(RISK_CAUSES) + "), evidence (object of observed true/false "
                   "variables), area (north, east, centre, south, west) for the risk of an area."),
}

# Kept for the tests and the report: one entry per tool.
TOOLS = [{"type": "function", "function": {"name": name, "description": text}}
         for name, text in TOOL_DESCRIPTIONS.items()]
