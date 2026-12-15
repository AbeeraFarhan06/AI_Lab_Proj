
"""Local LLM tools for the Autonomous Delivery semester project."""

import json
import math
from dataclasses import replace
from functools import lru_cache

from src.config import load_rules, make_problem
from src.demo import prepare_demo_plan, run_demo
from src.project_instance import PROJECT_SETTINGS_PATH
from src.search import ALGORITHMS, plan_route as _plan_route
from src.slip_tactics import POLICIES


@lru_cache(maxsize=1)
def _project_schedule_problem():
    """Cache the deterministic UCS costs and generated project CSP."""
    from src.city_scheduler import (
        build_project_problem,
        calculate_city_route_costs,
        load_project_settings,
    )
    from src.world import load_instance

    instance, grid, terrain_costs = load_instance()
    settings = load_project_settings(instance)
    project = dict(settings["project"])
    project["_delivery_stops"] = instance["delivery_stops"]
    route_costs, _ = calculate_city_route_costs(instance, grid, terrain_costs)
    return build_project_problem(project, route_costs, settings["generation_seed"])


def plan_route_tool(algorithm="astar", heuristic="custom", weight=1.7):
    """Plan a fog-safe route using an existing search algorithm."""

    if algorithm not in ALGORITHMS:
        return {
            "success": False,
            "error": f"Invalid algorithm. Choose from: {', '.join(ALGORITHMS)}"
        }
    if not isinstance(weight, (int, float)) or isinstance(weight, bool) \
            or not math.isfinite(weight) or weight <= 1:
        return {"success": False, "error": "weight must be finite and greater than 1."}

    try:
        problem, rules, belief, limits = prepare_demo_plan()

        result = _plan_route(
            belief,
            algorithm=algorithm,
            heuristic=heuristic,
            weight=weight,
            limits=limits,
            measure_memory=False
        )

        return {
            "success": result.status == "success",
            "result": result.to_dict(include_route=True)
        }

    except (ValueError, TypeError) as exc:
        return {"success": False, "error": str(exc)}



def simulate_tool(
    algorithm="astar",
    heuristic="custom",
    seed=None,
    max_steps=None,
    first_stop=None,
    slip=None,
    rival_period=None,
    stop_change=None,
    planning_max_expansions=None,
    planning_max_seconds=None,
    fog=None,
    tolls=None,
    fragile=None,
    fragile_stop_id=None,
    rival=None,
    policy=None,
):
    """Run the live dashboard simulation with any prompt-selected settings."""

    if algorithm not in ALGORITHMS:
        return {
            "tool_execution_success": False,
            "delivery_success": False,
            "error": f"Invalid algorithm. Choose from: {', '.join(ALGORITHMS)}"
        }

    if seed is not None and (type(seed) is not int or seed < 0):
        return {
            "tool_execution_success": False,
            "delivery_success": False,
            "error": "Seed must be a nonnegative integer."
        }

    if max_steps is not None and (
        type(max_steps) is not int or not 1 <= max_steps <= 500
    ):
        return {
            "tool_execution_success": False,
            "delivery_success": False,
            "error": "max_steps must be between 1 and 500."
        }

    if first_stop is not None and (type(first_stop) is not int or not 1 <= first_stop <= 5):
        return {
            "tool_execution_success": False,
            "delivery_success": False,
            "error": "first_stop must be a parcel ID from 1 to 5."
        }

    try:
        if policy is not None and policy not in POLICIES:
            raise ValueError(f"Unknown rival policy: {policy}")
        policy_options = None if policy is None else POLICIES[policy]
        horizon, detours = policy_options if policy_options is not None else (None, None)
        problem, rules, plan, episode = run_demo(
            algorithm=algorithm,
            slip=slip,
            stop_change=None if stop_change is None else tuple(stop_change),
            fog=fog,
            tolls=tolls,
            fragile=fragile,
            fragile_stop_id=fragile_stop_id,
            rival=rival,
            rival_period=rival_period,
            seed=seed,
            max_steps=max_steps,
            tactical_horizon=horizon,
            threat_detours=detours,
            heuristic=heuristic,
            planning_max_expansions=planning_max_expansions,
            planning_max_seconds=planning_max_seconds,
            first_stop=first_stop,
        )

        fields = (
            "status", "reason", "slips", "planning_calls", "blocked_moves",
            "movement_cost", "toll_used", "steps", "delivered_stops",
            "planning_statuses", "runtime_seconds", "trace", "initial_rival_position",
            "final_state", "replans_caused_by_slip", "threat_detours", "game_nodes",
            "initial_delay_steps"
        )

        summary = {
            key: episode[key]
            for key in fields
            if key in episode
        }

        # Delivery success means the episode reached its goal.
        delivery_success = episode.get("status") == "win"

        return {
            "tool_execution_success": True,
            "delivery_success": delivery_success,
            "seed": episode["seed"],
            "first_stop": first_stop,
            "settings": {
                "algorithm": algorithm,
                "heuristic": heuristic,
                "slip": rules["slip"]["probability"],
                "seed": episode["seed"],
                "rival_period": rules["rival"]["move_period"],
                "stop_change": stop_change,
                "planning_max_expansions": rules["simulation"]["planning_max_expansions"],
                "planning_max_seconds": rules["simulation"]["planning_max_seconds"],
                "fog": rules["fog"]["enabled"],
                "tolls": rules["tolls"]["enabled"],
                "fragile": rules["fragile"]["enabled"],
                "fragile_stop_id": rules["fragile"]["stop_id"],
                "rival": rules["rival"]["enabled"],
                "policy": policy,
            },
            "result": summary
        }

    except (ValueError, TypeError) as exc:
        return {
            "tool_execution_success": False,
            "delivery_success": False,
            "error": str(exc)
        }


def fragile_parcel_tool(terrain_code, carrying_fragile, current_health):
    """
    Check whether normal movement risks damaging the fragile parcel.
    Recommend careful movement when necessary.
    """

    if type(terrain_code) is not int or terrain_code not in range(4):
        return {
            "success": False,
            "error": "terrain_code must be an integer from 0 to 3."
        }

    if type(carrying_fragile) is not bool:
        return {
            "success": False,
            "error": "carrying_fragile must be true or false."
        }

    if type(current_health) is not int or current_health < 0:
        return {
            "success": False,
            "error": "current_health must be a nonnegative integer."
        }

    try:
        rules = load_rules()
        problem = make_problem(rules=rules)
        fragile = problem.fragile_rules

        if fragile is None:
            return {
                "success": False,
                "error": "Fragile-parcel rules are disabled."
            }

        if current_health > fragile.initial_health:
            return {
                "success": False,
                "error": "Current health exceeds the configured initial health."
            }

        if not carrying_fragile:
            return {
                "success": True,
                "recommendation": "normal",
                "reason": "The fragile parcel is not being carried."
            }

        if current_health == 0:
            return {
                "success": True,
                "recommendation": "no_movement",
                "reason": "The parcel is already broken."
            }

        is_rough = terrain_code in fragile.rough_terrain_codes

        if is_rough:
            normal_health = max(
                0,
                current_health - fragile.damage_per_entry
            )

            return {
                "success": True,
                "recommendation": "careful",
                "terrain_code": terrain_code,
                "normal_health_after_move": normal_health,
                "careful_health_after_move": current_health,
                "careful_extra_cost": fragile.careful_extra_cost,
                "reason": "Normal entry damages the fragile parcel."
            }

        return {
            "success": True,
            "recommendation": "normal",
            "terrain_code": terrain_code,
            "health_after_move": current_health,
            "reason": "This terrain does not damage the fragile parcel."
        }

    except (ValueError, TypeError) as exc:
        return {"success": False, "error": str(exc)}


def plan_route(algorithm="astar", heuristic="custom", weight=1.7):
    """Project-facing route-planning tool."""
    return plan_route_tool(
        algorithm=algorithm,
        heuristic=heuristic,
        weight=weight,
    )


def simulate(algorithm="astar", heuristic="custom", seed=None, max_steps=None, first_stop=None,
            slip=None, rival_period=None, stop_change=None, planning_max_expansions=None,
            planning_max_seconds=None, fog=None, tolls=None, fragile=None,
            fragile_stop_id=None, rival=None, policy=None):
    """Project-facing simulator tool."""
    return simulate_tool(
        algorithm=algorithm,
        heuristic=heuristic,
        seed=seed,
        max_steps=max_steps,
        first_stop=first_stop,
        slip=slip,
        rival_period=rival_period,
        stop_change=stop_change,
        planning_max_expansions=planning_max_expansions,
        planning_max_seconds=planning_max_seconds,
        fog=fog,
        tolls=tolls,
        fragile=fragile,
        fragile_stop_id=fragile_stop_id,
        rival=rival,
        policy=policy,
    )


def reschedule(algorithm="backtracking", seed=42, max_steps=10000):
    """Build and solve a schedule from the current city and project settings."""
    if algorithm not in {"backtracking", "min_conflicts"}:
        return {
            "success": False,
            "error": "algorithm must be backtracking or min_conflicts.",
        }
    if type(seed) is not int or seed < 0:
        return {"success": False, "error": "seed must be a nonnegative integer."}
    if type(max_steps) is not int or not 1 <= max_steps <= 100000:
        return {"success": False, "error": "max_steps must be from 1 to 100000."}

    try:
        from src.scheduling import solve_backtracking, solve_min_conflicts

        problem = _project_schedule_problem()
        if algorithm == "backtracking":
            result = solve_backtracking(problem)
        else:
            result = solve_min_conflicts(
                problem,
                max_steps=max_steps,
                seed=seed,
            )
        parcels = {parcel.parcel_id: parcel for parcel in problem.parcels}
        assignments = [
            {
                "parcel_id": parcel_id,
                "destination": parcels[parcel_id].destination,
                "vehicle_id": vehicle_id,
                "time_slot": slot,
            }
            for parcel_id, (vehicle_id, slot) in sorted(
                result.get("assignment", {}).items()
            )
        ]
        return {
            "success": result["success"],
            "algorithm": algorithm,
            "assignment_count": len(assignments),
            "expected_parcel_count": len(problem.parcels),
            "assignments": assignments,
            "nodes_expanded": result.get("nodes_expanded"),
            "runtime_seconds": result.get("runtime_seconds"),
            "max_route_cost": problem.max_route_cost,
        }
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return {"success": False, "error": str(exc)}


def query_risk(variable="delivery_delay", evidence=None, event_value=True):
    """Query the trained delivery-delay Bayesian network using exact inference."""
    try:
        from src.bayesian_network import (
            DELIVERY_DELAY,
            exact_probability,
            load_fitted_model,
        )

        fitted = load_fitted_model()
        if variable not in fitted.variables:
            return {
                "success": False,
                "error": f"Unknown risk variable: {variable}",
            }
        probability = exact_probability(
            fitted,
            variable,
            evidence=evidence,
            event_value=event_value,
        )
        return {
            "success": True,
            "variable": variable,
            "event_value": event_value,
            "evidence": evidence or {},
            "probability": probability,
            "percentage": round(probability * 100, 2),
            "model_sample_count": fitted.sample_count,
            "interpretation": (
                "Probability of delivery delay under the supplied evidence."
                if variable == DELIVERY_DELAY
                else "Exact probability computed from the trained Bayesian network."
            ),
        }
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return {"success": False, "error": str(exc)}


# Function definitions exposed to the Ollama model.

with PROJECT_SETTINGS_PATH.open(encoding="utf-8") as _settings_file:
    RISK_CAUSES = tuple(
        json.load(_settings_file)["project"]["risk"]["additional_causes"]
    )

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "plan_route",
            "description": (
                "Plan a delivery route using an existing search algorithm. "
                "The planner uses the current fog-safe observation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "algorithm": {
                        "type": "string",
                        "enum": list(ALGORITHMS),
                        "description": "Search algorithm to use."
                    },
                    "heuristic": {
                        "type": "string",
                        "description": "Heuristic name. Default is custom."
                    },
                    "weight": {
                        "type": "number",
                        "description": "Weighted A-star weight greater than 1; default 1.7."
                    }
                },
                "required": ["algorithm"],
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "simulate",
            "description": (
                "Execute a complete delivery episode using the existing "
                "simulator, including uncertainty and replanning."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "algorithm": {
                        "type": "string",
                        "enum": list(ALGORITHMS)
                    },
                    "heuristic": {
                        "type": "string"
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Optional nonnegative random seed."
                    },
                    "max_steps": {
                        "type": "integer",
                        "description": "Optional limit from 1 to 500."
                    },
                    "first_stop": {
                        "type": "integer",
                        "description": "Optional parcel ID to deliver before the other stops."
                    },
                    "slip": {"type": "number", "description": "Movement slip probability from 0 to 1."},
                    "rival_period": {"type": "integer", "description": "Turns between interceptor moves."},
                    "stop_change": {"type": "array", "items": {"type": "integer"},
                                    "description": "Stop ID, row, and column."},
                    "planning_max_expansions": {"type": "integer"},
                    "planning_max_seconds": {"type": "number"},
                    "fog": {"type": "boolean"},
                    "tolls": {"type": "boolean"},
                    "fragile": {"type": "boolean"},
                    "fragile_stop_id": {"type": "integer"},
                    "rival": {"type": "boolean"},
                    "policy": {"type": "string", "enum": list(POLICIES)},
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "reschedule",
            "description": (
                "Generate a feasible fleet schedule for the project parcels. "
                "Choose backtracking or min_conflicts. This suggests an "
                "assignment and does not change a saved schedule."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "algorithm": {
                        "type": "string",
                        "enum": ["backtracking", "min_conflicts"]
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Nonnegative seed for min-conflicts."
                    },
                    "max_steps": {
                        "type": "integer",
                        "description": "Min-conflicts step limit (1 to 100000)."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_risk",
            "description": (
                "Query the trained Bayesian network for an exact probability. "
                "Use delivery_delay for delivery-delay risk and pass observed "
                "evidence as true/false values. For chance of delay use "
                "event_value=true; use false only for the probability of no delay."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "variable": {
                        "type": "string",
                        "enum": ["weather", "rush_hour", "congestion", *RISK_CAUSES,
                                 "delivery_delay"],
                    },
                    "evidence": {
                        "type": "object",
                        "properties": {
                            key: {"type": "boolean"}
                            for key in ["weather", "rush_hour", "congestion",
                                        *RISK_CAUSES, "delivery_delay"]
                        },
                    },
                    "event_value": {"type": "boolean"},
                },
                "required": []
            }
        }
    }
]
