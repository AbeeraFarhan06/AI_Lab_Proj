"""Read editable demonstration dynamics separately from the instructor JSON."""
import hashlib
import json
from pathlib import Path

from src.branding import load_members
from src.delivery import DeliveryProblem
from src.twists import FragileRules, TollGate, TollRules
from src.world import ROOT, load_instance

DEMO_RULES = ROOT / "config/demo_rules.json"


def team_seed():
    key = "|".join(sorted(cms.strip().upper() for _, cms in load_members()))
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


def load_rules(path=DEMO_RULES):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for section in ("fog", "tolls", "fragile", "slip", "rival", "simulation"):
        if not isinstance(data.get(section), dict):
            raise ValueError(f"Missing rules section: {section}")
    if type(data["fog"]["radius"]) is not int or data["fog"]["radius"] < 1:
        raise ValueError("Fog radius must be at least 1.")
    if data["fog"]["geometry"] not in ("manhattan", "chebyshev"):
        raise ValueError("Unknown fog geometry.")
    if not 0 <= data["slip"]["probability"] <= 1:
        raise ValueError("Slip probability must be between 0 and 1.")
    if data["slip"]["model"] != "uniform_other_directions":
        raise ValueError("Unsupported slip model.")
    for key in ("depth", "local_radius", "lookahead", "spawn_min_distance", "move_period"):
        value = data["rival"].get(key, 1) if key == "move_period" else data["rival"][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"Rival {key} must be a positive integer.")
    return data


def make_problem(config_path=ROOT / "instance.json", rules=None):
    rules = load_rules() if rules is None else rules
    instance, grid, costs = load_instance(config_path)
    toll = rules["tolls"]
    tolls = TollRules(toll["initial_budget"], tuple(
        TollGate(tuple(gate["position"]), gate["fee"]) for gate in toll["gates"]
    )) if toll["enabled"] else TollRules()
    fragile = rules["fragile"]
    parcel = FragileRules(fragile["stop_id"], fragile["initial_health"],
                          frozenset(fragile["rough_terrain_codes"]), fragile["damage_per_entry"],
                          fragile["careful_extra_cost"]) if fragile["enabled"] else None
    return DeliveryProblem(grid, costs, tuple(instance["start"]),
                           tuple(tuple(p) for p in instance["delivery_stops"]), tolls, parcel)
