
"""Generate deterministic semester-project settings for the existing OEL city."""

import copy
import hashlib
import json
import random

from src.branding import load_members, team_stamp
from src.world import ROOT, load_instance

PROJECT_SETTINGS_PATH = ROOT / "config" / "project_settings.json"

# Documented design ranges. These are our design choices, not
# numerical ranges prescribed by the instructor.
PROJECT_RANGES = {
    "vehicle_count": (3, 5),
    "vehicle_capacity": (8, 15),
    "charging_bays": (1, 3),
    "parcels_per_day": (10, 15),
    "time_slots": (5, 8),
    "risk_factor": (0.3, 0.8),
}

PARCEL_CLASSES = ["standard", "fragile", "cold_chain", "hazmat"]

RISK_CAUSE_PAIRS = [
    ["vehicle_breakdown", "road_closure"],
    ["vehicle_breakdown", "equipment_failure"],
    ["road_closure", "power_outage"],
    ["equipment_failure", "power_outage"],
]

DISRUPTION_TYPES = [
    "weather_change",
    "vehicle_breakdown",
    "road_closure",
    "equipment_failure",
    "power_outage",
]


def deterministic_seed(members):
    """Build a reproducible seed from all group CMS IDs."""
    key = "|".join(sorted(cms.strip().upper() for _, cms in members))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def generate_project_settings(instance, members):
    """Generate reproducible project settings linked to the OEL city."""
    seed = deterministic_seed(members)
    rng = random.Random(seed)

    vehicle_count = rng.randint(*PROJECT_RANGES["vehicle_count"])
    vehicle_capacity = rng.randint(*PROJECT_RANGES["vehicle_capacity"])
    charging_bays = rng.randint(
        1,
        min(PROJECT_RANGES["charging_bays"][1], vehicle_count),
    )
    parcels_per_day = rng.randint(*PROJECT_RANGES["parcels_per_day"])
    time_slots = rng.randint(*PROJECT_RANGES["time_slots"])

    risk_factor = round(
        rng.uniform(*PROJECT_RANGES["risk_factor"]), 2
    )

    risk_causes = rng.choice(RISK_CAUSE_PAIRS)

    disruption_types = rng.sample(DISRUPTION_TYPES, 3)

    project = {
        "fleet": {
            "vehicle_count": vehicle_count,
            "vehicle_capacity": vehicle_capacity,
            "charging_bays": charging_bays,
        },
        "parcels": {
            "classes": copy.deepcopy(PARCEL_CLASSES),
            "parcels_per_day": parcels_per_day,
            "stress_test_size": parcels_per_day * 2,
        },
        "schedule": {
            "time_slots": time_slots,
        },
        "risk": {
            "additional_causes": list(risk_causes),
            "risk_factor": risk_factor,
        },
        "disruptions": [
            {"id": f"D{i + 1}", "type": event_type}
            for i, event_type in enumerate(disruption_types)
        ],
    }

    return {
        "schema_version": 1,
        "instance_id": instance["instance_id"],
        "team": [
            {"full_name": name, "cms_id": cms}
            for name, cms in members
        ],
        "project": project,
        "generation_seed": seed,
    }


def validate_project_settings(settings, instance):
    """Validate required settings and city linkage."""
    if settings.get("instance_id") != instance["instance_id"]:
        raise ValueError("Project settings refer to a different OEL city.")

    project = settings.get("project")
    if not isinstance(project, dict):
        raise ValueError("Missing project settings.")

    fleet = project.get("fleet", {})
    parcels = project.get("parcels", {})
    schedule = project.get("schedule", {})
    risk = project.get("risk", {})
    disruptions = project.get("disruptions")

    for key in ("vehicle_count", "vehicle_capacity", "charging_bays"):
        if type(fleet.get(key)) is not int or fleet[key] < 1:
            raise ValueError(f"Invalid fleet setting: {key}")

    if fleet["charging_bays"] > fleet["vehicle_count"]:
        raise ValueError("Charging bays cannot exceed vehicle count.")

    if type(parcels.get("parcels_per_day")) is not int:
        raise ValueError("parcels_per_day must be an integer.")

    if parcels["parcels_per_day"] < 1:
        raise ValueError("parcels_per_day must be positive.")

    if (type(parcels.get("stress_test_size")) is not int
            or parcels["stress_test_size"] <= parcels["parcels_per_day"]):
        raise ValueError("stress_test_size must exceed parcels_per_day.")

    if (
        not isinstance(parcels.get("classes"), list)
        or not parcels["classes"]
        or len(set(parcels["classes"])) != len(parcels["classes"])
    ):
        raise ValueError("Parcel classes must be a nonempty unique list.")

    if type(schedule.get("time_slots")) is not int or schedule["time_slots"] < 1:
        raise ValueError("time_slots must be a positive integer.")

    causes = risk.get("additional_causes")
    if not isinstance(causes, list) or len(causes) != 2 or len(set(causes)) != 2:
        raise ValueError("Exactly two additional risk causes (distinct) are required.")

    if not isinstance(risk.get("risk_factor"), (int, float)):
        raise ValueError("risk_factor must be numeric.")

    if not 0.0 <= risk["risk_factor"] <= 1.0:
        raise ValueError("risk_factor must be between 0 and 1.")

    if not isinstance(disruptions, list) or len(disruptions) != 3:
        raise ValueError("Exactly three disruption events are required.")

    if len({event.get("id") for event in disruptions}) != 3:
        raise ValueError("Disruption IDs must be unique.")

    if any(
        not isinstance(event, dict)
        or not event.get("id")
        or not event.get("type")
        for event in disruptions
    ):
        raise ValueError("Every disruption needs an ID and a type.")

    return True


def main():
    members = load_members()
    instance, _, _ = load_instance()

    settings = generate_project_settings(instance, members)
    validate_project_settings(settings, instance)

    PROJECT_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROJECT_SETTINGS_PATH.write_text(
        json.dumps(settings, indent=2) + "\n",
        encoding="utf-8",
    )

    print(team_stamp())
    print("Project settings generated successfully.")
    print("Linked OEL instance:", instance["instance_id"])
    print("Generation seed:", settings["generation_seed"])
    print("Generated project parameters:")
    print(json.dumps(settings["project"], indent=2))
    print("Saved:", PROJECT_SETTINGS_PATH)


if __name__ == "__main__":
    main()

