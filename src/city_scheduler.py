"""Build the Task 2 CSP from the project instance and the OEL city.

* Vehicles and their capabilities come straight from the instance
  (``vehicle_capabilities``); capacity is ``vehicle_capacity``.
* Travel costs between the depot and the stops come from the OEL planner's
  ``cost(a, b)`` (``src.oel_api``), as the brief asks for constraint (d).
* Tolls: the toll gates of our OEL twist lie on the cheapest paths out of the
  depot; the toll of each directed segment is the sum of gate fees on that
  path. Rule (f) limits each vehicle's daily toll.
* Parcels are our reproducible generated data (the instance gives only how
  many): class mix 60% standard / 20% per special class, one capacity unit
  each, a random stop, and a window of ``time_window_width_slots`` slots.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict

from src.branding import team_stamp
from src.config import load_rules
from src.project_instance import PROJECT_SETTINGS_PATH, validate_project_settings
from src.scheduling import (DEPOT, Parcel, SchedulingProblem, Vehicle,
                            solve_backtracking, solve_min_conflicts)
from src.world import load_instance


def load_project_settings(instance):
    with PROJECT_SETTINGS_PATH.open(encoding="utf-8") as source:
        settings = json.load(source)
    validate_project_settings(settings, instance)
    return settings


def _locations(instance):
    locations = {DEPOT: tuple(instance["start"])}
    locations.update({f"P{number}": tuple(stop)
                      for number, stop in enumerate(instance["delivery_stops"], start=1)})
    return locations


def calculate_city_route_costs(instance, grid=None, terrain_costs=None):
    """Directed depot/stop travel costs from the OEL ``cost(a, b)`` function.

    ``grid`` and ``terrain_costs`` are accepted for backward compatibility; the
    OEL API reads the same city files.
    """
    from src.oel_api import cost, plan

    locations = _locations(instance)
    route_costs, details = {}, {}
    for origin_label, origin in locations.items():
        for destination_label, destination in locations.items():
            if origin_label == destination_label:
                continue
            value = cost(origin, destination)
            key = (origin_label, destination_label)
            details[key] = {"origin": origin, "destination": destination,
                            "status": "success" if value != float("inf") else "unreachable",
                            "nodes_expanded": None, "runtime_seconds": 0.0}
            if value != float("inf"):
                route_costs[key] = float(value)
                details[key]["cost"] = float(value)
                details[key]["cells"] = plan(origin, [destination], algorithm="ucs",
                                             heuristic="zero")
    return route_costs, details


def calculate_segment_tolls(route_details, rules=None):
    """Toll paid on each directed segment: gate fees on its cheapest path."""
    rules = load_rules() if rules is None else rules
    gates = {tuple(gate["position"]): float(gate["fee"])
             for gate in rules.get("tolls", {}).get("gates", [])}
    tolls = {}
    for key, details in route_details.items():
        cells = details.get("cells") or []
        tolls[key] = sum(gates.get(tuple(cell), 0.0) for cell in cells[1:])
    return tolls


def build_vehicles(project):
    """Fleet from the instance: V0..V{n-1} with the given capabilities."""
    fleet = project["fleet"]
    capabilities = fleet.get("vehicle_capabilities")
    if capabilities is None:          # older settings files: every vehicle carries every class
        capabilities = [project["parcels"]["classes"]] * fleet["vehicle_count"]
    return tuple(Vehicle(vehicle_id=f"V{index}", capacity=fleet["vehicle_capacity"],
                         compatible_classes=frozenset(classes))
                 for index, classes in enumerate(capabilities))


def build_parcels(project, delivery_stops, seed, count=None, prefix="PKG"):
    """Generate reproducible parcels (our data; the instance gives the count)."""
    parcels_cfg = project["parcels"]
    slots = project["schedule"]["time_slots"]
    width = min(slots, parcels_cfg.get("time_window_width_slots", slots))
    specials = parcels_cfg.get("special_classes",
                               [c for c in parcels_cfg["classes"] if c != "standard"])
    mix = parcels_cfg.get("class_mix", {"standard": 0.6, "special_each": 0.2})
    count = parcels_cfg["parcels_per_day"] if count is None else count
    weight = float(parcels_cfg.get("weight", 1))
    rng = random.Random(seed ^ 0x5A17)
    parcels = []
    for number in range(count):
        draw = rng.random()
        if draw < mix["standard"] or not specials:
            parcel_class = "standard"
        else:
            parcel_class = specials[min(len(specials) - 1,
                                        int((draw - mix["standard"]) / mix["special_each"]))]
        earliest = rng.randint(0, slots - width)
        parcels.append(Parcel(parcel_id=f"{prefix}{number + 1:03d}", parcel_class=parcel_class,
                              weight=weight,
                              destination=f"P{rng.randint(1, len(delivery_stops))}",
                              earliest_slot=earliest, latest_slot=earliest + width - 1))
    return tuple(parcels)


def build_project_problem(project, route_costs, seed, segment_tolls=None, parcel_count=None):
    """The daily CSP (or a larger one with ``parcel_count``)."""
    vehicles = build_vehicles(project)
    parcels = build_parcels(project, project.get("_delivery_stops", []), seed,
                            count=parcel_count)
    return SchedulingProblem(
        vehicles=vehicles,
        parcels=parcels,
        time_slots=project["schedule"]["time_slots"],
        depot_capacity_per_slot=project["fleet"].get("depot_departures_per_slot",
                                                     project["fleet"]["charging_bays"]),
        route_costs=route_costs,
        slot_travel_budget=project["schedule"].get("slot_travel_budget", 150.0),
        segment_tolls=segment_tolls or {},
        toll_budget_per_vehicle=project.get("tolls", {}).get("vehicle_daily_budget", float("inf")),
    )


def city_problems(settings, instance, seed=None):
    """(daily CSP, stress CSP, route_costs, segment_tolls) for the instance."""
    route_costs, details = calculate_city_route_costs(instance)
    tolls = calculate_segment_tolls(details)
    project = dict(settings["project"])
    project["_delivery_stops"] = instance["delivery_stops"]
    seed = settings["generation_seed"] if seed is None else seed
    daily = build_project_problem(project, route_costs, seed, tolls)
    stress = build_project_problem(project, route_costs, seed + 1, tolls,
                                   parcel_count=project["parcels"]["stress_test_size"])
    return daily, stress, route_costs, tolls


CONSTRAINT_TABLE = [
    ("(a) Time window", "earliest_slot(p) <= slot(p) <= latest_slot(p)", "domain"),
    ("(b) Compatibility", "class(p) in capabilities(vehicle(p))", "domain"),
    ("(c) Capacity", "sum of weights on (v, s) <= capacity (6)", "group"),
    ("(d) Travel time", "cheapest closed depot tour of (v, s), via OEL cost(a, b), <= 150", "group"),
    ("(e) Depot", "vehicles leaving in slot s <= 3 (0 during a depot outage)", "slot"),
    ("(f) Toll budget (twist)", "tolls of all trips of v in the day <= 32", "vehicle"),
]


def print_schedule(problem, result, title):
    print(f"\n{title}")
    print("Success:", result["success"])
    if not result["success"]:
        print("No complete valid schedule was found.")
        return
    parcel_by_id = {parcel.parcel_id: parcel for parcel in problem.parcels}
    grouped = defaultdict(list)
    for parcel_id, (vehicle_id, slot) in result["assignment"].items():
        grouped[(slot, vehicle_id)].append(parcel_id)
    for slot, vehicle_id in sorted(grouped):
        parcels = [parcel_by_id[item] for item in sorted(grouped[(slot, vehicle_id)])]
        stops = sorted({parcel.destination for parcel in parcels})
        tour, cost, toll = problem.tour_info(stops)
        print(f"  slot {slot:2d} {vehicle_id}: {len(parcels)} parcels -> "
              f"{' -> '.join(tour)}  cost={cost:.0f} toll={toll:.0f}")
    print({key: value for key, value in result.items() if key != "assignment"})


def main():
    print(team_stamp())
    instance, _, _ = load_instance()
    settings = load_project_settings(instance)
    daily, stress, route_costs, tolls = city_problems(settings, instance)
    print("Vehicles:", [(v.vehicle_id, sorted(v.compatible_classes)) for v in daily.vehicles])
    print("Daily parcels:", len(daily.parcels), " stress parcels:", len(stress.parcels))
    print("Constraints:")
    for row in CONSTRAINT_TABLE:
        print("  ", " | ".join(row))
    print_schedule(daily, solve_backtracking(daily), "DAILY: BACKTRACKING + MRV + FORWARD CHECKING")
    print_schedule(stress, solve_min_conflicts(stress, max_steps=5000, seed=42),
                   "STRESS: MIN-CONFLICTS")


if __name__ == "__main__":
    main()
