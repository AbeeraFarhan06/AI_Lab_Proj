
"""Connect the generated project settings, OEL city, and CSP scheduler.

Travel estimates are UCS route costs, not elapsed clock time.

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
    Vehicle,
    Parcel,
    SchedulingProblem,
    solve_backtracking,
    solve_min_conflicts,
)
from src.search import plan_route
from src.world import load_instance


MAX_ROUTE_COST = 100.0


def load_project_settings(instance):
    """Load and validate settings linked to the current OEL city."""
    with PROJECT_SETTINGS_PATH.open(encoding="utf-8") as source:
        settings = json.load(source)

    validate_project_settings(settings, instance)
    return settings


def calculate_city_travel_costs(instance, grid, terrain_costs, vehicles):
    """Calculate UCS costs from the depot to every delivery stop."""
    depot = tuple(instance["start"])
    travel_costs = {}
    route_details = {}

    for number, destination_data in enumerate(
        instance["delivery_stops"], start=1
    ):
        destination = tuple(destination_data)
        label = f"P{number}"

        route_problem = DeliveryProblem(
            grid,
            terrain_costs,
            depot,
            (destination,),
        )

        result = plan_route(
            route_problem,
            algorithm="ucs",
            heuristic="zero",
        )

        if result.status != "success":
            raise RuntimeError(
                f"UCS could not find a route from {depot} "
                f"to {destination} ({label}): {result.status}"
            )

        route_cost = float(result.total_cost)

        route_details[label] = {
            "destination": destination,
            "cost": route_cost,
            "nodes_expanded": result.nodes_expanded,
            "runtime_seconds": result.runtime_seconds,
        }

        for vehicle in vehicles:
            travel_costs[(label, vehicle.vehicle_id)] = route_cost

    return travel_costs, route_details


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

        parcels.append(
            Parcel(
                parcel_id=f"PKG{number + 1:02d}",
                parcel_class=parcel_class,
                weight=weight,
                destination=f"P{destination_number}",
                earliest_slot=0,
                latest_slot=time_slots - 1,
            )
        )

    return tuple(parcels)


def build_project_problem(project, travel_costs, seed):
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
        route_costs=travel_costs,
        max_route_cost=MAX_ROUTE_COST,
    )


def print_schedule(problem, result, title):
    print(f"\n{title}")
    print("Success:", result["success"])

    if not result["success"]:
        print("No complete valid schedule was found.")
        return

    grouped = defaultdict(list)

    for parcel_id, (vehicle_id, slot) in result["assignment"].items():
        grouped[slot].append((vehicle_id, parcel_id))

    for slot in sorted(grouped):
        print(f"\nTime slot {slot + 1}:")

        for vehicle_id, parcel_id in sorted(grouped[slot]):
            print(f"  {vehicle_id}: {parcel_id}")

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

    travel_costs, route_details = calculate_city_travel_costs(
        instance,
        grid,
        terrain_costs,
        vehicles,
    )

    print("\nUCS depot-to-stop route costs:")

    for label, details in route_details.items():
        print(
            f"  {label} {details['destination']}: "
            f"cost={details['cost']:.2f}, "
            f"expanded={details['nodes_expanded']}, "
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
        route_costs=travel_costs,
        max_route_cost=MAX_ROUTE_COST,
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

