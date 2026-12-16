"""Task 4: the integrated control tower and the C0/C1/C2 comparison.

A simulated day has ``time_slots`` slots (12). The loop, slot by slot:

1. at a disruption slot of the instance, apply the event and **reschedule**
   all undelivered parcels with the CSP (C1/C2):
     - rival_swarm (slot 3, target 3): the rival gets 3 extra moves toward the
       vehicle's route at the start of every trip in that slot;
     - depot_outage (slot 5, target 1): no vehicle leaves the depot for 1 slot;
     - vehicle_breakdown (slot 9, target 0): vehicle V0 is out for the rest
       of the day;
2. every vehicle scheduled in this slot drives its trip in the simulator:
   depot -> its stops -> depot, with slips, fog, the interceptor rival and
   local traffic; in C2 the planner uses the Task 3 risk-aware costs;
3. parcels whose stop was not reached (interception or step limit) go back
   to the pending set and are rescheduled straight away (a "repair").

A parcel is on time when its stop is reached inside its window. Within a
trip, the slot of a delivery is the trip's start slot plus
floor(step / STEPS_PER_SLOT); a trip that runs long keeps the vehicle busy.

Configurations (same parcels, conditions and seeds on each day)
  C0  OEL planner only: no CSP. Each slot, each free vehicle loads the
      first ready parcels it can carry (first come, first served).
  C1  C0's planner with the CSP schedule (backtracking + MRV + forward
      checking) and rescheduling on disruptions.
  C2  C1 with risk-aware road costs c * (1 + lambda * P(delay | cell)).

Day conditions (weather, rush hour, a public event in one area, a sensor
outage) are drawn per day; the planner of C2 sees them as network evidence.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from dataclasses import replace

import numpy as np

from src.artifacts import mean_ci95, wilson95, write_csv, write_json
from src.bayesian_network import RUSH_HOUR, WEATHER, load_fitted_model
from src.branding import team_stamp
from src.city_scheduler import build_parcels, city_problems, load_project_settings
from src.config import load_rules
from src.delivery import DeliveryProblem
from src.risk_map import (AREAS, day_evidence, delay_probability, event_cause,
                          local_traffic_map, risk_multiplier)
from src.scheduling import count_violations, solve_backtracking, solve_min_conflicts
from src.search import plan_route
from src.simulator import simulate_episode
from src.world import load_instance

CONFIGS = ("C0", "C1", "C2")
STEPS_PER_SLOT = 80               # simulator steps in one time slot (assumption)
EVENT_DAY_PROBABILITY = 0.5       # chance of a public event somewhere on a day
DAY_RATES = {"weather": 0.25, "rush_hour": 0.35, "vehicle_issue": 0.12}


class ControlTower:
    """Shared, loaded once: city, instance settings, rules, network, CSP data."""

    def __init__(self, rival_enabled=True):
        self.instance, self.grid, self.terrain = load_instance()
        self.settings = load_project_settings(self.instance)
        self.project = dict(self.settings["project"])
        self.project["_delivery_stops"] = self.instance["delivery_stops"]
        self.rules = copy.deepcopy(load_rules())
        self.rules["rival"]["enabled"] = bool(rival_enabled)
        self.rules["fragile"]["enabled"] = False      # Task 4 parcels use CSP classes
        self.model = load_fitted_model()
        (self.daily_csp, self.stress_csp, self.route_costs,
         self.segment_tolls) = city_problems(self.settings, self.instance)
        self.depot = tuple(self.instance["start"])
        self.stops = [tuple(stop) for stop in self.instance["delivery_stops"]]
        self.risk_factor = float(self.project["risk"]["risk_factor"])
        self.disruptions = {event["slot"]: event for event in self.project["disruptions"]}

    # ------------------------------------------------------------ conditions
    def day_conditions(self, seed):
        rng = random.Random(seed * 7919 + 17)
        return {
            "weather": rng.random() < DAY_RATES["weather"],
            "rush_hour": rng.random() < DAY_RATES["rush_hour"],
            "vehicle_issue": rng.random() < DAY_RATES["vehicle_issue"],
            "event_area": (rng.choice(sorted(AREAS)) if rng.random() < EVENT_DAY_PROBABILITY
                           else None),
        }

    def evidence(self, conditions):
        evidence = day_evidence(self.model, conditions["weather"], conditions["rush_hour"],
                                conditions["vehicle_issue"])
        return evidence

    def day_parcels(self, seed):
        return build_parcels(self.project, self.instance["delivery_stops"], seed)

    def csp(self, parcels, first_slot=0, closed=frozenset(), unavailable=frozenset()):
        return replace(self.daily_csp, parcels=tuple(parcels), first_slot=first_slot,
                       depot_closed_slots=frozenset(closed), unavailable=frozenset(unavailable))

    # ------------------------------------------------------------------ trips
    def drive(self, stop_ids, conditions, config, seed, swarm_moves=0):
        """Simulate one depot tour; returns the outcome with delivery steps."""
        stops = tuple(self.stops[index - 1] for index in sorted(set(stop_ids)))
        multiplier = None
        if config == "C2":
            multiplier = risk_multiplier(self.model, self.grid.shape, self.evidence(conditions),
                                         self.risk_factor, conditions["event_area"])
        problem = DeliveryProblem(self.grid, self.terrain, self.depot, stops,
                                  cell_multiplier=multiplier)
        rules = copy.deepcopy(self.rules)
        rules["slip"]["probability"] = min(0.65, rules["slip"]["probability"]
                                           + 0.08 * conditions["weather"])
        delay = 0
        if conditions["vehicle_issue"]:
            rules["fog"]["radius"] = 1
            delay = 4
        congestion = 0.20 if conditions["rush_hour"] else 0.0
        outcome = simulate_episode(
            problem, rules, seed, algorithm="astar", heuristic="custom", keep_trace=True,
            traffic_wait_probability=0.02 + congestion,
            traffic_wait_map=local_traffic_map(self.grid.shape, conditions["event_area"]),
            initial_delay_steps=delay, rival_head_start_moves=swarm_moves)
        trace = outcome.pop("trace")
        base = DeliveryProblem(self.grid, self.terrain, self.depot, stops)
        outcome["route_cost"] = float(sum(base.entry_costs[tuple(step["state"]["position"])]
                                          for step in trace if step["movement_cost"] > 0))
        reached = {}
        city_ids = sorted(set(stop_ids))
        for step in trace:
            elapsed = step.get("elapsed_steps", step["step"])
            for local in step["state"]["delivered_stops"]:
                reached.setdefault(city_ids[local - 1], elapsed)
        outcome["reached_steps"] = reached
        # Cells driven and rival cells, for the dashboard's fleet-day view.
        outcome["path"] = [list(self.depot)] + [list(step["state"]["position"]) for step in trace]
        outcome["rival_path"] = [list(step["rival_position"]) for step in trace
                                 if step.get("rival_position") is not None]
        outcome["intercepted"] = outcome.get("reason") == "intercepted"
        outcome["slots_used"] = max(1, math.ceil(outcome.get("elapsed_steps", outcome["steps"])
                                                 / STEPS_PER_SLOT))
        return outcome


def _stop_id(parcel):
    return int(parcel.destination[1:])


def run_day(config, seed, tower):
    """Simulate one day for one configuration; returns the day's record."""
    conditions = tower.day_conditions(seed)
    parcels = {parcel.parcel_id: parcel for parcel in tower.day_parcels(seed)}
    pending = set(parcels)
    delivered_slot = {}
    slots = tower.project["schedule"]["time_slots"]
    busy_until = {vehicle.vehicle_id: 0 for vehicle in tower.daily_csp.vehicles}
    closed, unavailable = set(), set()
    route_cost, interceptions, trips = 0.0, 0, []
    disruption_log, reschedules, repairs = [], 0, 0
    assignment, schedule_ok, executed = {}, None, {}
    assignments_tried = 0
    first_schedule = []

    def reschedule(slot):
        nonlocal assignment, schedule_ok, assignments_tried
        if not pending:
            assignment = {}
            return True
        # Parcels whose window has passed are still delivered as soon as
        # possible (they already count as late).
        items = []
        for parcel_id in sorted(pending):
            parcel = parcels[parcel_id]
            if parcel.latest_slot < slot:
                parcel = replace(parcel, earliest_slot=slot, latest_slot=slots - 1)
            elif parcel.earliest_slot < slot:
                parcel = replace(parcel, earliest_slot=slot)
            items.append(parcel)
        problem = tower.csp(items, first_slot=slot, closed=closed, unavailable=unavailable)
        result = solve_backtracking(problem, time_limit=20)
        assignments_tried += result.get("assignments_tried", 0)
        deferred = []
        while not result["success"] and len(items) > 1:
            # Graceful degradation: drop the most constrained parcel to the
            # end of the day and solve the rest.
            victim = min(items, key=lambda item: (len(problem.domain(item)), item.parcel_id))
            items.remove(victim)
            deferred.append(victim.parcel_id)
            problem = tower.csp(items, first_slot=slot, closed=closed, unavailable=unavailable)
            result = solve_backtracking(problem, time_limit=20)
            assignments_tried += result.get("assignments_tried", 0)
        assignment = dict(result["assignment"]) if result["success"] else {}
        schedule_ok = (schedule_ok is not False) and result["success"] and not deferred
        return result["success"] and not deferred

    if config != "C0":
        reschedule(0)
        first_schedule = [{"parcel_id": key, "destination": parcels[key].destination,
                           "vehicle_id": value[0], "time_slot": value[1]}
                          for key, value in sorted(assignment.items())]

    for slot in range(slots):
        swarm = 0
        event = tower.disruptions.get(slot)
        if event is not None:
            if event["type"] == "rival_swarm":
                swarm = int(event["target"])
            elif event["type"] == "depot_outage":
                closed.update(range(slot, min(slots, slot + int(event["target"]))))
            elif event["type"] == "vehicle_breakdown":
                vehicle_id = f"V{int(event['target'])}"
                unavailable.update((vehicle_id, later) for later in range(slot, slots))
            elif event["type"] == "road_closure":
                pass                      # not in our instance
            elif event["type"] == "rush_parcel":
                pass                      # not in our instance
            record = {"event": event["type"], "epoch": slot, "slot": slot,
                      "target": event["target"], "pending_parcels": len(pending)}
            if config != "C0":
                reschedules += 1
                record["reschedule_success"] = bool(reschedule(slot))
            else:
                record["reschedule_success"] = None
            disruption_log.append(record)

        # Which vehicle leaves now, carrying which parcels.
        loads = {}
        if config == "C0":
            departures = 0
            capacity = 0 if slot in closed else tower.daily_csp.depot_capacity_per_slot
            for vehicle in tower.daily_csp.vehicles:
                if (departures >= capacity or busy_until[vehicle.vehicle_id] > slot
                        or (vehicle.vehicle_id, slot) in unavailable):
                    continue
                ready = [parcels[key] for key in sorted(pending)
                         if parcels[key].earliest_slot <= slot
                         and parcels[key].parcel_class in vehicle.compatible_classes]
                load = ready[:int(vehicle.capacity)]
                if load:
                    loads[vehicle.vehicle_id] = [item.parcel_id for item in load]
                    departures += 1
        else:
            for key, (vehicle_id, assigned_slot) in assignment.items():
                if assigned_slot == slot and key in pending:
                    loads.setdefault(vehicle_id, []).append(key)

        failed = False
        for index, (vehicle_id, keys) in enumerate(sorted(loads.items())):
            start = max(slot, busy_until[vehicle_id])
            if start >= slots:
                continue
            stop_ids = {_stop_id(parcels[key]) for key in keys}
            trip_seed = seed * 1000 + slot * 10 + int(vehicle_id[1:])
            outcome = tower.drive(stop_ids, conditions, config, trip_seed, swarm)
            route_cost += outcome["route_cost"]
            interceptions += int(outcome["intercepted"])
            busy_until[vehicle_id] = start + outcome["slots_used"]
            for key in keys:
                executed[key] = (vehicle_id, slot)
                step = outcome["reached_steps"].get(_stop_id(parcels[key]))
                if step is None:
                    failed = True
                    continue
                delivered_slot[key] = start + step // STEPS_PER_SLOT
                pending.discard(key)
            trips.append({"slot": slot, "vehicle_id": vehicle_id, "parcels": len(keys),
                          "stops": sorted(stop_ids), "status": outcome["status"],
                          "reason": outcome["reason"], "steps": outcome["steps"],
                          "route_cost": outcome["route_cost"], "start_slot": start,
                          "parcel_ids": list(keys), "path": outcome["path"],
                          "rival_path": outcome["rival_path"],
                          "delivered_stops": sorted(outcome["reached_steps"])})
            if disruption_log and disruption_log[-1]["slot"] == slot:
                disruption_log[-1].setdefault("trip_status", outcome["status"])
                disruption_log[-1].setdefault("trip_reason", outcome["reason"])
        if failed and config != "C0" and slot + 1 < slots:
            repairs += 1
            reschedule(slot + 1)

    on_time = sum(1 for key, value in delivered_slot.items()
                  if value <= parcels[key].latest_slot and value >= parcels[key].earliest_slot
                  and value < slots)
    # C0: rules broken by what was actually loaded. C1/C2: rules broken by the
    # CSP's schedule (0 whenever the solver succeeded).
    plan = executed if config == "C0" else {row["parcel_id"]: (row["vehicle_id"], row["time_slot"])
                                            for row in first_schedule}
    violations = count_violations(tower.csp(parcels.values()), plan)
    first = trips[0] if trips else {"status": "none", "reason": "no_trips", "steps": 0}
    return {
        "configuration": config, "day": seed, "rival_enabled": bool(tower.rules["rival"]["enabled"]),
        "weather": conditions["weather"], "rush_hour": conditions["rush_hour"],
        "event_area": conditions["event_area"] or "", "vehicle_issue": conditions["vehicle_issue"],
        "parcels_total": len(parcels), "parcels_on_time": on_time,
        "parcels_delivered": len(delivered_slot),
        "parcel_on_time_rate": on_time / len(parcels),
        "on_time": int(on_time == len(parcels)),
        "route_cost": route_cost, "rival_interceptions": interceptions, "trips": len(trips),
        "constraint_violations": violations,
        "schedule_success": None if config == "C0" else bool(schedule_ok),
        "assignments_tried": assignments_tried,
        "reschedules": reschedules, "repairs": repairs,
        "schedule_assignment": first_schedule, "disruptions": disruption_log,
        "trip_log": trips,
        "parcels": [{"parcel_id": p.parcel_id, "class": p.parcel_class, "stop": _stop_id(p),
                     "window": [p.earliest_slot, p.latest_slot],
                     "delivered_slot": delivered_slot.get(p.parcel_id)} for p in parcels.values()],
        "route_status": first["status"], "route_reason": first["reason"],
        "route_steps": first["steps"],
    }


def scheduling_trials(tower, seed, mc_seeds=10):
    """Task 2 table: both methods on the daily and the stress instance."""
    rows = []
    for label, csp in (("daily", tower.daily_csp),
                       (f"stress_{len(tower.stress_csp.parcels)}", tower.stress_csp)):
        result = solve_backtracking(csp, time_limit=120)
        rows.append({"instance": label, "method": "backtracking_mrv_forward_checking",
                     "parcel_count": len(csp.parcels), "runs": 1,
                     "success": result["success"], "success_runs": int(result["success"]),
                     "assignments_tried": result["assignments_tried"],
                     "nodes_expanded": result["nodes_expanded"], "backtracks": result["backtracks"],
                     "runtime_seconds": result["runtime_seconds"],
                     "violations": count_violations(csp, result["assignment"]) if result["success"] else None,
                     "steps": None})
        for method, kwargs in (("min_conflicts", {}),
                               ("min_conflicts_random_start", {"random_start": True})):
            runs = [solve_min_conflicts(csp, max_steps=5000, seed=seed + k, **kwargs)
                    for k in range(mc_seeds)]
            rows.append({"instance": label, "method": method, "parcel_count": len(csp.parcels),
                         "runs": mc_seeds, "success": all(run["success"] for run in runs),
                         "success_runs": sum(run["success"] for run in runs),
                         "assignments_tried": float(np.mean([run["assignments_tried"] for run in runs])),
                         "nodes_expanded": None, "backtracks": None,
                         "runtime_seconds": float(np.mean([run["runtime_seconds"] for run in runs])),
                         "violations": float(np.mean([run["violations"] for run in runs])),
                         "steps": float(np.mean([run["steps"] for run in runs])),
                         "restarts": float(np.mean([run.get("restarts", 0) for run in runs]))})
    return rows


def risk_route_example(tower):
    """Task 3 step 3: one route that changes because of the risk."""
    conditions = {"weather": False, "rush_hour": True, "vehicle_issue": False, "event_area": "east"}
    evidence = tower.evidence(conditions)
    cause = event_cause(tower.model)
    base_problem = DeliveryProblem(tower.grid, tower.terrain, tower.depot, tuple(tower.stops))
    multiplier = risk_multiplier(tower.model, tower.grid.shape, evidence, tower.risk_factor, "east")
    risky = DeliveryProblem(tower.grid, tower.terrain, tower.depot, tuple(tower.stops),
                            cell_multiplier=multiplier)
    base_plan = plan_route(base_problem, algorithm="astar", heuristic="custom")
    risk_plan = plan_route(risky, algorithm="astar", heuristic="custom")
    base_cells = [state.position for state in base_plan.states]
    risk_cells = [state.position for state in risk_plan.states]
    return {
        "evidence": {**evidence, f"{cause} (east area)": True},
        "event_area": "east",
        "delay_probability": delay_probability(tower.model, {**evidence, cause: True}),
        "delay_probability_outside_area": delay_probability(tower.model, {**evidence, cause: False}),
        "risk_factor": tower.risk_factor,
        "baseline_status": base_plan.status, "risk_status": risk_plan.status,
        "baseline_cost": base_plan.total_cost,
        "risk_cost": risk_plan.total_cost,
        "risk_route_real_cost": float(sum(base_problem.entry_costs[c] for c in risk_cells[1:])),
        "baseline_positions": [list(c) for c in base_cells],
        "risk_positions": [list(c) for c in risk_cells],
        "route_changed": base_cells != risk_cells,
    }


def summarise(trials):
    summaries = {}
    for config in CONFIGS:
        group = [row for row in trials if row["configuration"] == config]
        summaries[config] = {
            "days": len(group),
            "parcel_on_time_rate": wilson95(sum(r["parcels_on_time"] for r in group),
                                            sum(r["parcels_total"] for r in group)),
            "daily_parcel_on_time": mean_ci95([r["parcel_on_time_rate"] for r in group]),
            "on_time_rate": wilson95(sum(r["on_time"] for r in group), len(group)),
            "parcels_delivered": mean_ci95([r["parcels_delivered"] for r in group]),
            "constraint_violations": mean_ci95([r["constraint_violations"] for r in group]),
            "total_route_cost": mean_ci95([r["route_cost"] for r in group]),
            "rival_interceptions": mean_ci95([r["rival_interceptions"] for r in group]),
            "trips": mean_ci95([r["trips"] for r in group]),
            "schedule_success_rate": (None if config == "C0" else
                                      wilson95(sum(int(bool(r["schedule_success"])) for r in group),
                                               len(group))),
            "mean_reschedules": mean_ci95([r["reschedules"] for r in group]),
            "mean_repairs": mean_ci95([r["repairs"] for r in group]),
        }
    return summaries


def run_project(days=10, seed=458060, rival_enabled=True, progress=True):
    if type(rival_enabled) is not bool:
        raise ValueError("rival_enabled must be a boolean.")
    tower = ControlTower(rival_enabled)
    trials_table = scheduling_trials(tower, seed)
    mode = "rival_on" if rival_enabled else "rival_off"
    write_csv("tables/project_scheduling_trials.csv", trials_table)
    write_csv(f"tables/project_scheduling_trials_{mode}.csv", trials_table)
    trials = []
    for day in range(days):
        for config in CONFIGS:
            row = run_day(config, seed + day, tower)
            trials.append(row)
            if progress:
                print(f"day {day + 1}/{days} {config}: on time {row['parcels_on_time']}/"
                      f"{row['parcels_total']}, cost {row['route_cost']:.0f}, "
                      f"interceptions {row['rival_interceptions']}", flush=True)
    summaries = summarise(trials)
    csv_rows = [{key: value for key, value in row.items() if key not in ("trip_log", "parcels")}
                for row in trials]
    write_csv("tables/project_daily_trials.csv", csv_rows)
    write_csv(f"tables/project_daily_trials_{mode}.csv", csv_rows)
    payload = {
        "instance_id": tower.instance["instance_id"], "days": days, "base_seed": seed,
        "rival_enabled": rival_enabled,
        "stress_test_size": len(tower.stress_csp.parcels),
        "configurations": summaries, "scheduling_trials": trials_table,
        "risk_route_comparison": risk_route_example(tower),
        "disruptions": tower.project["disruptions"],
        "assumptions": {
            "C0": "OEL planner only; no CSP: each free vehicle loads the first ready parcels it can carry.",
            "C1": "C0 planner plus the CSP schedule (backtracking + MRV + forward checking), rescheduled at each disruption and after failed trips.",
            "C2": "C1 plus risk-aware costs c * (1 + lambda * P(delay | cell)) from the Bayesian network.",
            "steps_per_slot": STEPS_PER_SLOT,
            "day_condition_rates": {**DAY_RATES, "public_event": EVENT_DAY_PROBABILITY},
            "areas": AREAS,
            "rival_swarm": "rival gets `target` extra moves toward the route at the start of each trip in that slot",
            "depot_outage": "no departures for `target` slots",
            "vehicle_breakdown": "vehicle V<target> unavailable for the rest of the day",
        },
        "caveats": [
            "Parcels, day conditions and cause effects are our documented simulation assumptions.",
            "Confidence intervals describe seeded simulated days, not real delivery performance.",
        ],
    }
    path = write_json("experiments/project_comparison.json", payload)
    write_json(f"experiments/project_comparison_{mode}.json", payload)
    print(team_stamp())
    print("Saved", path)
    for config, summary in summaries.items():
        rate = summary["parcel_on_time_rate"]
        print(f"{config}: on-time {rate['rate']:.1%} [{rate['low']:.1%}, {rate['high']:.1%}]  "
              f"cost {summary['total_route_cost']['mean']:.0f}  "
              f"interceptions {summary['rival_interceptions']['mean']:.2f}")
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
