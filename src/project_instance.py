"""Semester-project settings taken from the instructor's generator.

The settings come from ``oel_instance.py --project`` (``make_project_extension``)
for the three CMS IDs in ``team.json``. Nothing in the instance is invented
here: this module only copies the instructor's values into the layout the rest
of the code reads, and adds a few clearly labelled design assumptions
(``DESIGN_ASSUMPTIONS``) that the instance does not specify, such as how many
vehicles the depot can load in one slot.

Run ``python -m src.project_instance`` to (re)write config/project_settings.json.
At the viva, edit a value in that file (for example ``vehicle_capacity``) and
rerun the experiments, or edit ``team.json`` and rerun this module.
"""

import copy
import hashlib
import json

from oel_instance import make_project_extension
from src.branding import load_members, team_stamp
from src.world import ROOT, load_instance

PROJECT_SETTINGS_PATH = ROOT / "config" / "project_settings.json"

# Values the instance does not give. Each is a documented design choice.
DESIGN_ASSUMPTIONS = {
    # Constraint (e). The instance has 1 charging bay. With capacity 6 and 12
    # slots, one departure per slot carries at most 1 x 12 x 6 = 72 parcels,
    # so the 147-parcel stress test would be infeasible by counting alone.
    # ceil(147 / (12 x 6)) = 3, so the depot loads at most 3 vehicles a slot.
    "depot_departures_per_slot": 3,
    # Constraint (d). A slot lasts 150 cost units of the OEL planner: a
    # vehicle's closed depot tour in one slot must cost at most this much.
    "slot_travel_budget": 150.0,
    # Constraint (f), from the toll_gates_budget twist. Each vehicle may pay
    # at most this much toll in one day (the OEL episode budget was 12 for a
    # single trip; a fleet vehicle makes several trips a day). 32 is the
    # smallest round value at which min-conflicts solves the stress test
    # reliably while the rule still binds there (backtracking uses 150 of 160).
    "vehicle_daily_toll_budget": 32,
    # Parcel generation: each parcel uses one unit of vehicle capacity, so
    # capacity 6 means six parcels per trip. Share of parcels per class.
    "parcel_weight": 1,
    "class_mix": {"standard": 0.6, "special_each": 0.2},
}


def deterministic_seed(members):
    """Seed for our generated parcels, from all group CMS IDs."""
    key = "|".join(sorted(cms.strip().upper() for _, cms in members))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def generate_project_settings(instance, members):
    """Build project settings from the instructor's project extension."""
    cms_ids = [cms for _, cms in members]
    official = make_project_extension(cms_ids)
    classes = ["standard"] + list(official["special_parcel_classes"])
    disruptions = [
        {"id": f"D{index}", "slot": event["slot"], "type": event["type"],
         "target": event["target"]}
        for index, event in enumerate(official["disruptions"], start=1)
    ]
    project = {
        "fleet": {
            "vehicle_count": official["fleet_size"],
            "vehicle_capacity": official["vehicle_capacity"],
            "vehicle_capabilities": copy.deepcopy(official["vehicle_capabilities"]),
            "charging_bays": official["charging_bays"],
            "depot_departures_per_slot": DESIGN_ASSUMPTIONS["depot_departures_per_slot"],
        },
        "parcels": {
            "classes": classes,
            "special_classes": list(official["special_parcel_classes"]),
            "parcels_per_day": official["parcels_per_day"],
            "stress_test_size": official["stress_test_parcels"],
            "time_window_width_slots": official["time_window_width_slots"],
            "weight": DESIGN_ASSUMPTIONS["parcel_weight"],
            "class_mix": copy.deepcopy(DESIGN_ASSUMPTIONS["class_mix"]),
        },
        "schedule": {
            "time_slots": official["horizon_slots"],
            "slot_travel_budget": DESIGN_ASSUMPTIONS["slot_travel_budget"],
        },
        "tolls": {
            "vehicle_daily_budget": DESIGN_ASSUMPTIONS["vehicle_daily_toll_budget"],
        },
        "risk": {
            "additional_causes": list(official["bn_extra_causes"]),
            "risk_factor": official["risk_lambda"],
        },
        "disruptions": disruptions,
    }
    return {
        "schema_version": 2,
        "source": "oel_instance.py --project (make_project_extension)",
        "instance_id": instance["instance_id"],
        "team": [{"full_name": name, "cms_id": cms} for name, cms in members],
        "project": project,
        "official_extension": official,
        "design_assumptions": copy.deepcopy(DESIGN_ASSUMPTIONS),
        "generation_seed": deterministic_seed(members),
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
    capabilities = fleet.get("vehicle_capabilities")
    if capabilities is not None:
        if (not isinstance(capabilities, list)
                or len(capabilities) != fleet["vehicle_count"]
                or not all(isinstance(item, list) and item for item in capabilities)):
            raise ValueError("vehicle_capabilities needs one class list per vehicle.")
    if type(parcels.get("parcels_per_day")) is not int or parcels["parcels_per_day"] < 1:
        raise ValueError("parcels_per_day must be a positive integer.")
    if (type(parcels.get("stress_test_size")) is not int
            or parcels["stress_test_size"] <= parcels["parcels_per_day"]):
        raise ValueError("stress_test_size must exceed parcels_per_day.")
    classes = parcels.get("classes")
    if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
        raise ValueError("Parcel classes must be a nonempty unique list.")
    if capabilities is not None:
        for parcel_class in classes:
            if not any(parcel_class in item for item in capabilities):
                raise ValueError(f"No vehicle can carry {parcel_class} parcels.")
    if type(schedule.get("time_slots")) is not int or schedule["time_slots"] < 1:
        raise ValueError("time_slots must be a positive integer.")
    causes = risk.get("additional_causes")
    if not isinstance(causes, list) or len(causes) != 2 or len(set(causes)) != 2:
        raise ValueError("Exactly two additional risk causes (distinct) are required.")
    if not isinstance(risk.get("risk_factor"), (int, float)):
        raise ValueError("risk_factor must be numeric.")
    if not (0.0 <= risk["risk_factor"] < float("inf")):
        raise ValueError("risk_factor must be finite and nonnegative.")
    if not isinstance(disruptions, list) or len(disruptions) != 3:
        raise ValueError("Exactly three disruption events are required.")
    if any(not isinstance(event, dict) or not event.get("id") or not event.get("type")
           for event in disruptions):
        raise ValueError("Every disruption needs an ID and a type.")
    if len({event.get("id") for event in disruptions}) != 3:
        raise ValueError("Disruption IDs must be unique.")
    for event in disruptions:
        slot = event.get("slot", 0)
        if type(slot) is not int or not 0 <= slot < schedule["time_slots"]:
            raise ValueError("Every disruption slot must lie inside the day.")
    return True


def main():
    members = load_members()
    instance, _, _ = load_instance()
    settings = generate_project_settings(instance, members)
    validate_project_settings(settings, instance)
    PROJECT_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROJECT_SETTINGS_PATH.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(team_stamp())
    print("Project settings from oel_instance.py --project")
    print("Linked OEL instance:", instance["instance_id"])
    print(json.dumps(settings["project"], indent=2))
    print("Saved:", PROJECT_SETTINGS_PATH)


if __name__ == "__main__":
    main()
