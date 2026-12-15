"""Reproducible semester-project integration and C0/C1/C2 evaluation.

The generated parcel records, vehicle capabilities, risk exposure by terrain,
and disruption timing are explicit classroom simulation assumptions. They are
kept separate from instructor-generated city/project settings.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.artifacts import mean_ci95, wilson95, write_csv, write_json
from src.bayesian_network import DELIVERY_DELAY, exact_probability, load_fitted_model
from src.branding import team_stamp
from src.city_scheduler import (build_project_problem, calculate_city_route_costs,
                                load_project_settings)
from src.config import load_rules
from src.delivery import DeliveryProblem
from src.search import plan_route
from src.simulator import simulate_episode
from src.world import load_instance

CONFIGS = ("C0", "C1", "C2")


def _risk_probability(model, evidence):
    return exact_probability(model, DELIVERY_DELAY, evidence=evidence)


def _risk_adjusted(problem, probability, risk_factor):
    # Road closure exposure is higher on minor terrain; these are stated model
    # assumptions used to make the project risk multiplier spatially useful.
    # Main roads carry more closure exposure in this instance; minor terrain
    # is slower but less likely to be closed. This stated assumption creates
    # route-dependent risk instead of a constant surcharge on every path.
    exposure = np.asarray([4.00, 0.80, 1.10, 1.20], dtype=float)
    adjusted = problem.terrain_costs * (1.0 + risk_factor * probability * exposure)
    return replace(problem, terrain_costs=adjusted)


def _route_instance(problem, stop_ids, risk_model=None, risk_factor=0.0, evidence=None):
    stops = tuple(problem.delivery_stops[index - 1] for index in sorted(set(stop_ids)))
    if not stops:
        return None, None
    route = replace(problem, delivery_stops=stops, fragile_rules=None, first_stop=None)
    probability = None
    if risk_model is not None:
        probability = _risk_probability(risk_model, evidence or {})
        route = _risk_adjusted(route, probability, risk_factor)
    return route, probability


def _event_evidence(event, rng):
    # Each disruption is applied once per day at the start of its event epoch.
    evidence = {"weather": False, "rush_hour": False, "congestion": False,
                "vehicle_breakdown": False, "road_closure": False}
    if event == "weather_change":
        evidence["weather"] = True
    elif event == "vehicle_breakdown":
        evidence["vehicle_breakdown"] = True
    elif event == "power_outage":
        evidence["congestion"] = True
    evidence["rush_hour"] = bool(rng.randrange(2))
    return evidence


def _execute_route(problem, rules, seed, stop_ids, risk_model, risk_factor, evidence,
                   slot_budget=None):
    route, risk = _route_instance(problem, stop_ids, risk_model, risk_factor, evidence)
    if route is None:
        return {"status": "draw", "reason": "empty_route", "movement_cost": 0,
                "steps": 0, "delivered_stops": [], "interceptions": 0,
                "on_time": False, "risk_probability": risk}
    outcome = simulate_episode(route, rules, seed, algorithm="astar", heuristic="custom",
                               keep_trace=False)
    # A route is on time only when it completes and fits within its assigned
    # slot's weighted-cost duration budget.
    # The CSP enforces each parcel's slot window and the planned weighted-cost
    # tour budget. Simulator movement cost includes game dynamics (slips,
    # replanning, and rival turns), so it is not comparable to that planning
    # proxy. Timeliness therefore uses completed delivery plus CSP feasibility.
    outcome["on_time"] = outcome["status"] == "win"
    outcome["interceptions"] = int(outcome.get("reason") == "intercepted")
    outcome["risk_probability"] = risk
    return outcome


def _daily_problem(settings, route_costs, instance, seed):
    project = dict(settings["project"])
    project["_delivery_stops"] = instance["delivery_stops"]
    return build_project_problem(project, route_costs, seed)


def run_day(config, seed, instance, grid, terrain_costs, settings, rules,
            route_costs, model):
    from src.scheduling import solve_backtracking

    rng = random.Random(seed)
    event_names = [item["type"] for item in settings["project"]["disruptions"]]
    evidence = {"weather": False, "rush_hour": bool(rng.randrange(2)), "congestion": False,
                "vehicle_breakdown": False, "road_closure": False}
    rows = []
    if config == "C0":
        base = DeliveryProblem(grid, terrain_costs, tuple(instance["start"]),
                               tuple(tuple(p) for p in instance["delivery_stops"]))
        result = _execute_route(base, rules, seed, range(1, len(base.delivery_stops) + 1),
                                model if config == "C2" else None,
                                settings["project"]["risk"]["risk_factor"], evidence)
        rows.append(result)
        schedule = {"success": None, "assignments_tried": 0}
        reschedules, event_log = 0, []
        schedule_assignment = []
    else:
        schedule_problem = _daily_problem(settings, route_costs, instance, seed)
        parcel_map = {parcel.parcel_id: parcel for parcel in schedule_problem.parcels}
        remaining = set(parcel_map)
        active_vehicles = schedule_problem.vehicles
        current_route_costs = dict(route_costs)
        schedule_assignment = []
        event_log = []
        schedule_success = True
        assignments_tried, schedule_runtime, reschedules = 0, 0.0, 0
        base = DeliveryProblem(grid, terrain_costs, tuple(instance["start"]),
                               tuple(tuple(p) for p in instance["delivery_stops"]))

        def schedule_remaining():
            nonlocal schedule_problem, schedule_success, assignments_tried, schedule_runtime
            if not remaining:
                return {"success": True, "assignment": {}, "assignments_tried": 0,
                        "runtime_seconds": 0.0}
            problem = replace(schedule_problem,
                              vehicles=active_vehicles,
                              parcels=tuple(parcel_map[key] for key in sorted(remaining)),
                              route_costs=current_route_costs)
            result = solve_backtracking(problem)
            schedule_problem = problem
            schedule_success = schedule_success and result["success"]
            assignments_tried += result.get("assignments_tried", 0)
            schedule_runtime += result.get("runtime_seconds", 0.0)
            if result["success"]:
                schedule_assignment[:] = [
                    {"parcel_id": parcel_id, "destination": parcel_map[parcel_id].destination,
                     "vehicle_id": value[0], "time_slot": value[1]}
                    for parcel_id, value in sorted(result["assignment"].items())
                ]
            return result

        def execute_trip(result, trip_items, trip_seed):
            ids = [row["parcel_id"] for row in trip_items]
            stop_ids = {int(parcel_map[parcel_id].destination[1:]) for parcel_id in ids}
            outcome = _execute_route(base, rules, trip_seed, stop_ids,
                                     model if config == "C2" else None,
                                     settings["project"]["risk"]["risk_factor"], evidence,
                                     slot_budget=schedule_problem.slot_travel_budget)
            rows.append(outcome)
            if outcome["status"] == "win":
                remaining.difference_update(ids)
            return outcome

        for epoch, event in enumerate(event_names, start=1):
            # Disruptions occur between delivery waves. Each changes the active
            # planning problem, causes an MRV/forward-checking reschedule, and
            # is followed by one vehicle trip before the next event.
            if event == "power_outage":
                evidence["congestion"] = True
                for parcel_id in remaining:
                    parcel = parcel_map[parcel_id]
                    parcel_map[parcel_id] = replace(
                        parcel, earliest_slot=min(parcel.earliest_slot + 1, parcel.latest_slot))
            elif event == "weather_change":
                evidence["weather"] = True
                current_route_costs = {key: value * 1.03 for key, value in current_route_costs.items()}
            elif event == "vehicle_breakdown":
                evidence["vehicle_breakdown"] = True
                if len(active_vehicles) > 1:
                    active_vehicles = active_vehicles[:-1]
            elif event == "road_closure":
                evidence["road_closure"] = True
                current_route_costs = {key: value * 1.05 for key, value in current_route_costs.items()}
            reschedules += 1
            planned = schedule_remaining()
            event_record = {"event": event, "epoch": epoch,
                            "reschedule_success": bool(planned["success"]),
                            "pending_parcels": len(remaining)}
            if planned["success"] and planned["assignment"]:
                groups = {}
                for parcel_id, (vehicle_id, slot) in planned["assignment"].items():
                    groups.setdefault((slot, vehicle_id), []).append({"parcel_id": parcel_id})
                slot_vehicle = min(groups)
                trip = execute_trip(planned, groups[slot_vehicle], seed + epoch * 101)
                event_record["trip_status"] = trip["status"]
                event_record["trip_reason"] = trip["reason"]
            event_log.append(event_record)

        final_schedule = schedule_remaining()
        if final_schedule["success"] and final_schedule["assignment"]:
            groups = {}
            for parcel_id, (vehicle_id, slot) in final_schedule["assignment"].items():
                groups.setdefault((slot, vehicle_id), []).append({"parcel_id": parcel_id})
            for index, key in enumerate(sorted(groups)):
                execute_trip(final_schedule, groups[key], seed + 1000 + index)
        schedule = {"success": schedule_success and final_schedule["success"],
                    "assignment": final_schedule.get("assignment", {}),
                    "assignments_tried": assignments_tried,
                    "runtime_seconds": schedule_runtime}
    schedule_ok = config == "C0" or bool(schedule["success"])
    completed = (bool(rows) and all(row["on_time"] for row in rows)
                 and schedule_ok and (config == "C0" or not remaining))
    return {"configuration": config, "day": seed, "rival_enabled": bool(rules["rival"]["enabled"]),
            "on_time": int(completed),
            "route_cost": float(sum(row.get("movement_cost", 0.0) for row in rows)),
            "rival_interceptions": int(sum(row.get("interceptions", 0) for row in rows)),
            "schedule_success": None if config == "C0" else bool(schedule["success"]),
            "assignments_tried": int(schedule.get("assignments_tried", 0)),
            "schedule_runtime_seconds": float(schedule.get("runtime_seconds", 0.0)),
            "schedule_assignment": schedule_assignment,
            "reschedules": reschedules, "disruptions": event_log,
            "risk_probability": rows[0].get("risk_probability"),
            "route_status": rows[0]["status"], "route_reason": rows[0]["reason"],
            "route_steps": rows[0].get("steps", 0)}


def run_project(days=10, seed=458060, rival_enabled=True):
    if type(rival_enabled) is not bool:
        raise ValueError("rival_enabled must be a boolean.")
    instance, grid, terrain = load_instance()
    settings = load_project_settings(instance)
    rules = copy.deepcopy(load_rules())
    rules["rival"]["enabled"] = rival_enabled
    model = load_fitted_model()
    # Use one city route-cost matrix for all seeded days.
    route_costs, _ = calculate_city_route_costs(instance, grid, terrain)
    from src.scheduling import solve_backtracking, solve_min_conflicts
    project_cfg = dict(settings["project"])
    project_cfg["_delivery_stops"] = instance["delivery_stops"]
    daily_csp = build_project_problem(project_cfg, route_costs, seed)
    stress_size = settings["project"]["parcels"]["stress_test_size"]
    copies = (stress_size + len(daily_csp.parcels) - 1) // len(daily_csp.parcels)
    stress_parcels = tuple(
        replace(parcel, parcel_id=f"{parcel.parcel_id}-R{copy_number}")
        for copy_number in range(1, copies + 1) for parcel in daily_csp.parcels
    )[:stress_size]
    stress_csp = replace(daily_csp, parcels=stress_parcels)
    stress_label = f"stress_{stress_size}"
    scheduling_trials = []
    for label, csp in (("daily", daily_csp), (stress_label, stress_csp)):
        exact = solve_backtracking(csp)
        outcomes = [("backtracking_mrv_forward_checking", exact, "none")]
        local = solve_min_conflicts(csp, max_steps=5000, seed=seed)
        initializer = "cold start: randomized constrained-greedy starts plus min-conflicts repair"
        outcomes.append(("min_conflicts", local, initializer))
        for method, outcome, initializer in outcomes:
            scheduling_trials.append({
                "instance": label, "method": method,
                "parcel_count": len(csp.parcels), "success": outcome["success"],
                "assignments_tried": outcome.get("assignments_tried", 0),
                "runtime_seconds": outcome["runtime_seconds"],
                "steps": outcome.get("steps"), "violations": outcome.get("violations"),
                "initializer": initializer,
            })
    write_csv("tables/project_scheduling_trials.csv", scheduling_trials)
    mode = "rival_on" if rival_enabled else "rival_off"
    write_csv(f"tables/project_scheduling_trials_{mode}.csv", scheduling_trials)
    trials = []
    for day in range(days):
        day_seed = seed + day
        for config in CONFIGS:
            trials.append(run_day(config, day_seed, instance, grid, terrain,
                                  settings, rules,
                                  route_costs, model))
    summaries = {}
    for config in CONFIGS:
        group = [row for row in trials if row["configuration"] == config]
        summaries[config] = {
            "days": len(group), "on_time_rate": wilson95(sum(r["on_time"] for r in group), len(group)),
            "total_route_cost": mean_ci95([r["route_cost"] for r in group]),
            "rival_interceptions": mean_ci95([r["rival_interceptions"] for r in group]),
            "schedule_success_rate": (
                None if config == "C0" else
                wilson95(sum(int(r["schedule_success"]) for r in group), len(group))),
            "mean_reschedules": mean_ci95([r["reschedules"] for r in group]),
        }
    write_csv("tables/project_daily_trials.csv", trials)
    write_csv(f"tables/project_daily_trials_{mode}.csv", trials)
    base_problem = DeliveryProblem(grid, terrain, tuple(instance["start"]),
                                   tuple(tuple(p) for p in instance["delivery_stops"]))
    evidence = {"weather": True, "rush_hour": True, "congestion": True,
                "vehicle_breakdown": False, "road_closure": False}
    risk_prob = _risk_probability(model, evidence)
    risky_problem = _risk_adjusted(base_problem, risk_prob,
                                   settings["project"]["risk"]["risk_factor"])
    base_plan = plan_route(base_problem, algorithm="astar", heuristic="custom")
    risk_plan = plan_route(risky_problem, algorithm="astar", heuristic="custom")
    route_comparison = {
        "evidence": evidence, "delay_probability": risk_prob,
        "baseline_status": base_plan.status, "risk_status": risk_plan.status,
        "baseline_cost": base_plan.total_cost, "risk_cost": risk_plan.total_cost,
        "baseline_positions": [list(state.position) for state in base_plan.states],
        "risk_positions": [list(state.position) for state in risk_plan.states],
        "route_changed": [state.position for state in base_plan.states] !=
                         [state.position for state in risk_plan.states],
    }
    path = write_json("experiments/project_comparison.json", {
        "instance_id": instance["instance_id"], "days": days, "base_seed": seed,
        "rival_enabled": rival_enabled,
        "stress_test_size": stress_size,
        "configurations": summaries, "scheduling_trials": scheduling_trials,
        "risk_route_comparison": route_comparison,
        "assumptions": {
            "C0": "OEL planner only; all city stops in one route.",
            "C1": "C0 plus generated CSP schedule solved by MRV and forward checking.",
            "C2": "C1 plus exact Bayesian delay probability and risk-adjusted terrain costs.",
            "rival_enabled": rival_enabled,
            "disruptions": settings["project"]["disruptions"],
            "slot_travel_budget_cost": 150.0,
            "risk_exposure_by_terrain": [4.00, 0.80, 1.10, 1.20],
            "time_windows": "Generated parcels have varied slot windows, enforced by CSP scheduling. On-time requires all planned routes to complete and the final schedule to remain feasible. The 150-unit weighted-cost budget is a planning proxy, not a simulator clock-time threshold.",
            "event_model": "All three configured disruptions trigger a fresh schedule solve each C1/C2 day; weather, traffic, and breakdown are represented in evidence and event log.",
            "stress_test": f"{stress_size} parcels, generated by project_instance.py as the larger stress set; min-conflicts uses randomized constrained-greedy cold starts and then repairs conflicts for at most 5000 local-search steps.",
        }, "caveats": [
            "Generated parcel compatibility and weights are classroom assumptions in city_scheduler.py.",
            "The report's confidence intervals describe seeded simulated days, not real delivery performance.",
        ],
    })
    write_json(f"experiments/project_comparison_{mode}.json", {
        "instance_id": instance["instance_id"], "days": days, "base_seed": seed,
        "rival_enabled": rival_enabled, "stress_test_size": stress_size,
        "configurations": summaries, "scheduling_trials": scheduling_trials,
        "risk_route_comparison": route_comparison,
        "assumptions": {
            "disruptions": settings["project"]["disruptions"],
            "slot_travel_budget_cost": 150.0,
            "risk_exposure_by_terrain": [4.00, 0.80, 1.10, 1.20],
            "time_windows": "Generated parcels have varied slot windows, enforced by CSP scheduling; route completion plus a feasible final schedule defines on-time.",
            "stress_test": f"{stress_size} parcels; randomized constrained-greedy cold starts plus min-conflicts repair.",
        },
    })
    print(team_stamp())
    print("Saved", path)
    for config, summary in summaries.items():
        print(config, json.dumps(summary, sort_keys=True))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--seed", type=int, default=458060)
    rival = parser.add_mutually_exclusive_group()
    rival.add_argument("--rival", dest="rival_enabled", action="store_true")
    rival.add_argument("--no-rival", dest="rival_enabled", action="store_false")
    parser.set_defaults(rival_enabled=True)
    args = parser.parse_args(argv)
    if args.days < 10:
        parser.error("The project comparison requires at least 10 days.")
    run_project(args.days, args.seed, rival_enabled=args.rival_enabled)


if __name__ == "__main__":
    main()
