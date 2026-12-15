
"""Generate deterministic semester-project settings for the existing OEL city."""

import hashlib
import json
from pathlib import Path

from src.branding import load_members, team_stamp
from src.world import ROOT, load_instance

PROJECT_SETTINGS_PATH = ROOT / "config" / "project_settings.json"

# These are project-design defaults, not instructor-assigned values.
# They can be adjusted once the instructor's exact instance parameters
# or group-specific requirements are confirmed.
PROJECT_DEFAULTS = {
    "fleet": {
        "vehicle_count": 4,
        "vehicle_capacity": 10,
        "charging_bays": 2,
    },
    "parcels": {
        "classes": ["standard", "fragile", "cold_chain", "hazmat"],
        "parcels_per_day": 12,
    },
    "schedule": {
        "time_slots": 6,
    },
    "risk": {
        "additional_causes": ["vehicle_breakdown", "road_closure"],
        "risk_factor": 0.5,
    },
    "disruptions": [
        {"id": "D1", "type": "weather_change"},
        {"id": "D2", "type": "vehicle_breakdown"},
        {"id": "D3", "type": "road_closure"},
    ],
}


def deterministic_seed(members):
    """Build a reproducible seed from all group CMS IDs."""
    key = "|".join(sorted(cms.strip().upper() for _, cms in members))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def generate_project_settings(instance, members):
    """Create project settings linked to the existing OEL city."""
    seed = deterministic_seed(members)

    settings = {
        "schema_version": 1,
        "instance_id": instance["instance_id"],
        "team": [
            {"full_name": name, "cms_id": cms}
            for name, cms in members
        ],
        "project": PROJECT_DEFAULTS,
        "generation_seed": seed,
    }

    return settings


def validate_project_settings(settings, instance):
    """Validate the required project settings and city linkage."""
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

    if type(parcels.get("parcels_per_day")) is not int:
        raise ValueError("parcels_per_day must be an integer.")

    if not isinstance(parcels.get("classes"), list) or not parcels["classes"]:
        raise ValueError("At least one parcel class is required.")

    if type(schedule.get("time_slots")) is not int or schedule["time_slots"] < 1:
        raise ValueError("time_slots must be a positive integer.")

    if len(risk.get("additional_causes", [])) != 2:
        raise ValueError("Exactly two additional risk causes are required.")

    if not isinstance(risk.get("risk_factor"), (int, float)):
        raise ValueError("risk_factor must be numeric.")

    if not isinstance(disruptions, list) or len(disruptions) != 3:
        raise ValueError("Exactly three disruption events are required.")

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
    print("Saved:", PROJECT_SETTINGS_PATH)


if __name__ == "__main__":
    main()
