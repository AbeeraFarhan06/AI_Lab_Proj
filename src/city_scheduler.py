
"""Connect the generated project settings, OEL city, and CSP scheduler.

Travel estimates are UCS cost units, not physical minutes. The project models
the slot duration as a weighted-cost budget and requires each closed tour to
fit that budget before a vehicle can begin work in a later slot.

Parcel records are reproducible demonstration data generated from the
project seed. They are not instructor-supplied parcel records.

For this initial integration, charging_bays is used as the per-slot
depot departure limit. This is a documented modelling assumption.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict

from src.branding import team_stamp
from src.delivery import DeliveryProblem
from src.project_instance import (
    PROJECT_SETTINGS_PATH,
    validate_project_settings,
)
from src.scheduling import (
    DEPOT,
    Vehicle,
    Parcel,
    SchedulingProblem,
    solve_backtracking,
    solve_min_conflicts,
)
from src.search import plan_route
from src.world import load_instance


# This budget applies to the full closed tour, including the return to depot.
MAX_ROUTE_COST = 150.0
# Weighted OEL route-cost units serve as each slot's travel-time proxy.
MAX_SLOT_TRAVEL_COST = 150.0


def fragile_hazmat_separation(problem, assignment):
    """Group twist: keep fragile and hazmat cargo on separate trips."""
    parcels = {parcel.parcel_id: parcel for parcel in problem.parcels}
    by_vehicle_slot = {}
    for parcel_id, value in assignment.items():
        by_vehicle_slot.setdefault(value, set()).add(parcels[parcel_id].parcel_class)
    return all(not ({"fragile", "hazmat"} <= parcel_classes)
               for parcel_classes in by_vehicle_slot.values())


def load_project_settings(instance):
    """Load and validate settings linked to the current OEL city."""
    with PROJECT_SETTINGS_PATH.open(encoding="utf-8") as source:
        settings = json.load(source)

    validate_project_settings(settings, instance)
    return settings


def calculate_city_route_costs(instance, grid, terrain_costs):
    """Calculate directed UCS costs between the depot and all city stops."""
    locations = {DEPOT: tuple(instance["start"])}
    locations.update({
        f"P{number}": tuple(destination)
        for number, destination in enumerate(
            instance["delivery_stops"], start=1
        )
    })
    route_costs = {}
    route_details = {}

    for origin_label, origin in locations.items():
        for destination_label, destination in locations.items():
            if origin_label == destination_label:
                continue

            route_problem = DeliveryProblem(
                grid,
                terrain_costs,
                origin,
                (destination,),
            )

            result = plan_route(
                route_problem,
                algorithm="ucs",
                heuristic="zero",
            )

            key = (origin_label, destination_label)
            details = {
                "origin": origin,
                "destination": destination,
                "status": result.status,
                "nodes_expanded": result.nodes_expanded,
                "runtime_seconds": result.runtime_seconds,
            }
            if result.status == "success":
                route_cost = float(result.total_cost)
                route_costs[key] = route_cost
                details["cost"] = route_cost
            route_details[key] = details

    return route_costs, route_details


def build_vehicles(project):
    """Build a demonstration fleet using generated fleet parameters."""
    fleet_settings = project["fleet"]
    parcel_classes = frozenset(project["parcels"]["classes"])

    vehicle_count = fleet_settings["vehicle_count"]
    capacity = fleet_settings["vehicle_capacity"]

    # Compatibility patterns are illustrative design choices.
    compatibility_patterns = (
        {"standard", "fragile"},
        {"standard", "cold_chain"},
        {"standard", "hazmat"},
        {"standard", "fragile", "cold_chain"},
        set(parcel_classes),
    )

    vehicles = []

    for number in range(vehicle_count):
        pattern = compatibility_patterns[
            number % len(compatibility_patterns)
        ]

        compatible = frozenset(pattern.intersection(parcel_classes))

        # Ensure every parcel class can be carried by at least one vehicle.
        if number == vehicle_count - 1:
            compatible = parcel_classes

        vehicles.append(
            Vehicle(
                vehicle_id=f"V{number + 1}",
                capacity=capacity,
                compatible_classes=compatible,
            )
        )

    return tuple(vehicles)


def build_parcels(project, delivery_stops, seed):
    """Generate reproducible illustrative parcels from project settings."""
    parcel_settings = project["parcels"]
    time_slots = project["schedule"]["time_slots"]

    parcel_classes = parcel_settings["classes"]
    parcel_count = parcel_settings["parcels_per_day"]

    rng = random.Random(seed ^ 0x5A17)

    parcels = []

    for number in range(parcel_count):
        parcel_class = parcel_classes[number % len(parcel_classes)]
        destination_number = (number % len(delivery_stops)) + 1

        weight = float(rng.randint(1, 3))
        earliest_slot = number % min(3, time_slots)
        window_width = max(2, time_slots - 3)
        latest_slot = min(time_slots - 1, earliest_slot + window_width)

        parcels.append(
            Parcel(
                parcel_id=f"PKG{number + 1:02d}",
                parcel_class=parcel_class,
                weight=weight,
                destination=f"P{destination_number}",
                earliest_slot=earliest_slot,
                latest_slot=latest_slot,
            )
        )

    return tuple(parcels)


def build_project_problem(project, route_costs, seed):
    """Build the CSP using generated fleet and parcel settings."""
    vehicles = build_vehicles(project)

    parcels = build_parcels(
        project,
        project.get("_delivery_stops", []),
        seed,
    )

    return SchedulingProblem(
        vehicles=vehicles,
        parcels=parcels,
        time_slots=project["schedule"]["time_slots"],
        depot_capacity_per_slot=project["fleet"]["charging_bays"],
        route_costs=route_costs,
        max_route_cost=MAX_ROUTE_COST,
        slot_travel_budget=MAX_SLOT_TRAVEL_COST,
        extra_constraint=fragile_hazmat_separation,
    )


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

    for slot in sorted({slot for slot, _ in grouped}):
        print(f"\nTime slot {slot + 1}:")

        for assigned_slot, vehicle_id in sorted(grouped):
            if assigned_slot != slot:
                continue
            parcel_ids = sorted(grouped[(assigned_slot, vehicle_id)])
            parcels = [parcel_by_id[parcel_id] for parcel_id in parcel_ids]
            destinations = [parcel.destination for parcel in parcels]
            tour = problem.best_vehicle_tour(destinations)
            total_load = sum(parcel.weight for parcel in parcels)
            print(
                f"  {vehicle_id}: parcels={parcel_ids}, "
                f"destinations={destinations}, load={total_load:g}"
            )
            if not problem.route_costs:
                print("    Route estimate unavailable.")
            elif tour is None:
                print("    No complete route exists for this vehicle tour.")
            else:
                route, route_cost = tour
                print(
                    f"    Route: {' -> '.join(route)}; "
                    f"route cost={route_cost:.2f}"
                )

    print("\nPerformance:")
    for key, value in result.items():
        if key != "assignment":
            print(f"  {key}: {value}")


def main():
    print(team_stamp())
    print("\nAUTONOMOUS DELIVERY - CITY/CSP INTEGRATION")

    instance, grid, terrain_costs = load_instance()
    settings = load_project_settings(instance)
    project = settings["project"]

    print("City instance:", instance["instance_id"])
    print("Grid dimensions:", grid.shape)
    print("Depot:", tuple(instance["start"]))
    print("Delivery stops:", instance["delivery_stops"])

    vehicles = build_vehicles(project)

    route_costs, route_details = calculate_city_route_costs(
        instance,
        grid,
        terrain_costs,
    )

    print("\nUCS directed route-segment costs:")

    for (origin_label, destination_label), details in route_details.items():
        cost_text = (
            f"{details['cost']:.2f}"
            if "cost" in details else "unreachable"
        )
        print(
            f"  {origin_label} -> {destination_label}: "
            f"cost={cost_text}, expanded={details['nodes_expanded']}, "
            f"runtime={details['runtime_seconds']:.6f}s"
        )

    # Pass the actual city stop labels into the parcel generator.
    project_for_scheduler = dict(project)
    project_for_scheduler["_delivery_stops"] = instance["delivery_stops"]

    parcels = build_parcels(
        project_for_scheduler,
        instance["delivery_stops"],
        settings["generation_seed"],
    )

    problem = SchedulingProblem(
        vehicles=vehicles,
        parcels=parcels,
        time_slots=project["schedule"]["time_slots"],
        depot_capacity_per_slot=project["fleet"]["charging_bays"],
        route_costs=route_costs,
        max_route_cost=MAX_ROUTE_COST,
        slot_travel_budget=MAX_SLOT_TRAVEL_COST,
        extra_constraint=fragile_hazmat_separation,
    )

    print("\nGENERATED CSP CONFIGURATION")
    print("Generation seed:", settings["generation_seed"])
    print("Vehicles:", len(problem.vehicles))
    print("Vehicle capacity:", problem.vehicles[0].capacity)
    print("Parcels:", len(problem.parcels))
    print("Parcel classes:", project["parcels"]["classes"])
    print("Time slots:", problem.time_slots)
    print("Depot departures allowed per slot:",
          problem.depot_capacity_per_slot)
    print("Maximum illustrative UCS route cost:", MAX_ROUTE_COST)

    backtracking_result = solve_backtracking(problem)

    print_schedule(
        problem,
        backtracking_result,
        "BACKTRACKING + MRV + FORWARD CHECKING",
    )

    min_conflicts_result = solve_min_conflicts(
        problem,
        max_steps=10000,
        seed=42,
    )

    print_schedule(
        problem,
        min_conflicts_result,
        "MIN-CONFLICTS",
    )


if __name__ == "__main__":
    main()

