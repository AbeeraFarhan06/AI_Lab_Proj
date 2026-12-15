"""Local Qwen dispatcher for the smart-city delivery control tower."""

import json
import math

import ollama

from src.heuristics import NAMES as HEURISTIC_NAMES
from src.llm.tools import (
    RISK_CAUSES,
    plan_route,
    query_risk,
    reschedule,
    simulate,
)
from src.search import ALGORITHMS

MODEL = "qwen3:4b"
TOOL_FUNCTIONS = {
    "plan_route": plan_route,
    "simulate": simulate,
    "reschedule": reschedule,
    "query_risk": query_risk,
}
TOOL_ARGUMENT_RULES = {
    "plan_route": {"required": {"algorithm"}, "optional": {"heuristic", "weight"}},
    "simulate": {
        "required": set(),
        "optional": {"algorithm", "heuristic", "seed", "max_steps"},
    },
    "reschedule": {
        "required": set(),
        "optional": {"algorithm", "seed", "max_steps"},
    },
    "query_risk": {"required": set(), "optional": {"variable", "evidence"}},
}


def _chat_json(prompt, num_predict=128):
    response = None
    for attempt in range(2):
        try:
            response = ollama.chat(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                think=False,
                format="json",
                options={
                    "temperature": 0,
                    "num_predict": num_predict,
                    "repeat_penalty": 1.1 if attempt else 1.0,
                },
            )
            break
        except Exception:
            if attempt:
                raise
    return json.loads(response.message.content or "{}")


def _classify_request(user_request):
    prompt = (
        "Select exactly one project function based on the user's requested task. Function meanings: "
        "plan_route finds a delivery path; simulate runs a complete delivery episode; "
        "reschedule assigns parcels to vehicles/time slots using backtracking or min_conflicts; "
        "query_risk calculates a Bayesian probability. An algorithm name does not determine the "
        "function by itself: A-star for finding a path means plan_route, A-star for running an "
        "episode means simulate, and min-conflicts/backtracking for parcel assignments means "
        "reschedule. Examples: 'Find a path using UCS' -> plan_route; 'Run a delivery episode "
        "using A-star' -> simulate; 'Assign parcels to vehicles with min-conflicts' -> reschedule; "
        "'Chance of delay given congestion?' -> query_risk. "
        "Return JSON with key function only. User request: " + user_request.strip()
    )
    payload = _chat_json(prompt, num_predict=64)
    return payload.get("function", payload.get("name", payload.get("tool")))


def _argument_prompt(name, user_request, correction=None):
    if name == "plan_route":
        instructions = (
            f"plan_route args: algorithm one of {', '.join(ALGORITHMS)}; "
            f"heuristic one of {', '.join(HEURISTIC_NAMES)}; optional weight > 1. "
            "Defaults are astar, custom, and weight 1.7."
        )
    elif name == "simulate":
        instructions = (
            f"simulate args: algorithm one of {', '.join(ALGORITHMS)}; "
            f"heuristic one of {', '.join(HEURISTIC_NAMES)}; optional nonnegative seed "
            "and max_steps 1-500. Defaults are astar and custom."
        )
    elif name == "reschedule":
        instructions = (
            "reschedule args: algorithm backtracking or min_conflicts; optional "
            "nonnegative seed and max_steps 1-100000. Default algorithm is backtracking."
        )
    else:
        instructions = (
            f"query_risk args: variable weather, rush_hour, congestion, "
            f"{', '.join(RISK_CAUSES)}, or delivery_delay; evidence is an object "
            "mapping observed variables to true or false. Default variable is delivery_delay."
        )
    prompt = (
        f"Return JSON only with key arguments for function {name}. {instructions} "
        "Only include values stated or implied by the request; do not add fields from "
        "other functions. User request: " + user_request.strip()
    )
    if correction:
        prompt += f" Correction: {correction}"
    return prompt


def _extract_arguments(name, user_request, correction=None):
    payload = _chat_json(_argument_prompt(name, user_request, correction), num_predict=192)
    arguments = payload.get("arguments", payload)
    return arguments if isinstance(arguments, dict) else arguments


def validate_tool_arguments(name, arguments):
    """Validate function name, argument shape, supported options and values."""
    if name not in TOOL_FUNCTIONS:
        return False, f"Unknown tool: {name}"
    if not isinstance(arguments, dict):
        return False, "Tool arguments must be an object."

    rules = TOOL_ARGUMENT_RULES[name]
    supplied = set(arguments)
    missing = rules["required"] - supplied
    unexpected = supplied - rules["required"] - rules["optional"]
    if missing:
        return False, f"Missing required arguments: {sorted(missing)}"
    if unexpected:
        return False, f"Unexpected arguments: {sorted(unexpected)}"

    if "algorithm" in arguments:
        algorithm = arguments["algorithm"]
        allowed = {"backtracking", "min_conflicts"} if name == "reschedule" else set(ALGORITHMS)
        if not isinstance(algorithm, str) or algorithm not in allowed:
            return False, f"Invalid algorithm. Choose from: {', '.join(sorted(allowed))}."
    if "heuristic" in arguments:
        heuristic = arguments["heuristic"]
        if not isinstance(heuristic, str) or heuristic not in HEURISTIC_NAMES:
            return False, f"Invalid heuristic. Choose from: {', '.join(HEURISTIC_NAMES)}."
    if "weight" in arguments:
        weight = arguments["weight"]
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) \
                or not math.isfinite(weight) or weight <= 1:
            return False, "weight must be finite and greater than 1."
    if "seed" in arguments:
        seed = arguments["seed"]
        if type(seed) is not int or seed < 0:
            return False, "seed must be a nonnegative integer."
    if "max_steps" in arguments:
        maximum = 100000 if name == "reschedule" else 500
        limit = arguments["max_steps"]
        if type(limit) is not int or not 1 <= limit <= maximum:
            return False, f"max_steps must be between 1 and {maximum}."

    if name == "query_risk":
        variables = {"weather", "rush_hour", "congestion", *RISK_CAUSES, "delivery_delay"}
        variable = arguments.get("variable", "delivery_delay")
        if not isinstance(variable, str) or variable not in variables:
            return False, f"variable must be one of {sorted(variables)}."
        evidence = arguments.get("evidence", {})
        if not isinstance(evidence, dict):
            return False, "evidence must be an object of Boolean observations."
        if variable in evidence:
            return False, "The query variable cannot also be evidence."
        unknown = set(evidence) - variables
        if unknown:
            return False, f"Unknown evidence variables: {sorted(unknown)}."
        if any(type(value) is not bool for value in evidence.values()):
            return False, "Evidence values must be true or false."
    return True, None


def _result_is_valid(name, result):
    if name == "simulate":
        return result.get("tool_execution_success") is True
    if name == "plan_route":
        return bool(result.get("result", {}).get("status"))
    if name == "reschedule":
        return "success" in result and "error" not in result
    return result.get("success") is True


def _format_response(name, result):
    if name == "plan_route":
        route = result.get("result", {})
        algorithm = route.get("algorithm", "planner")
        if route.get("status") == "success":
            return (
                f"{algorithm} found a route costing {route.get('total_cost')}. "
                f"Expanded {route.get('nodes_expanded')} nodes."
            )
        return f"The route planner ended with status {route.get('status')}; no route was reported."
    if name == "simulate":
        episode = result.get("result", {})
        outcome = "Delivery succeeded" if result.get("delivery_success") else "Delivery did not complete"
        return (
            f"{outcome}: simulator status {episode.get('status')} "
            f"({episode.get('reason')}); {episode.get('steps')} steps, seed {result.get('seed')}."
        )
    if name == "reschedule":
        if result.get("success"):
            return (
                f"Generated a schedule for {result.get('assignment_count')} of "
                f"{result.get('expected_parcel_count')} parcels using {result.get('algorithm')}."
            )
        return f"No complete schedule was found using {result.get('algorithm')}."
    if result.get("success"):
        return (
            f"Estimated probability of {result['variable']} being true given "
            f"{result.get('evidence', {})}: {result['percentage']:.2f}% "
            f"(model trained on {result['model_sample_count']} simulator episodes)."
        )
    return f"Risk query failed: {result.get('error', 'unknown error')}"


def dispatch_request(user_request, max_tool_calls=5):
    """Classify a request, extract arguments, validate, and execute one project tool."""
    if not isinstance(user_request, str) or not user_request.strip():
        return {"success": False, "error": "Please provide a nonempty request."}
    if type(max_tool_calls) is not int or not 1 <= max_tool_calls <= 10:
        return {"success": False, "error": "max_tool_calls must be from 1 to 10."}

    tool_log = []
    try:
        name = _classify_request(user_request)
        arguments = _extract_arguments(name, user_request)
        valid, validation_error = validate_tool_arguments(name, arguments)
        retried = False
        if not valid:
            fields = sorted(
                TOOL_ARGUMENT_RULES[name]["required"]
                | TOOL_ARGUMENT_RULES[name]["optional"]
            ) if name in TOOL_ARGUMENT_RULES else []
            arguments = _extract_arguments(
                name,
                user_request,
                correction=(
                    f"Previous arguments were rejected: {validation_error}. "
                    f"Allowed fields: {fields}. Correct the arguments."
                ),
            )
            valid, validation_error = validate_tool_arguments(name, arguments)
            retried = True
        log_entry = {
            "tool": name,
            "arguments": arguments,
            "valid": valid,
            "selection_retried": retried,
        }
        if not valid:
            log_entry["validation_error"] = validation_error
            return {
                "success": False,
                "error": f"Tool request rejected: {validation_error}",
                "tool_calls": 0,
                "tool_log": [log_entry],
            }

        result = TOOL_FUNCTIONS[name](**arguments)
        log_entry["result"] = result
        tool_log.append(log_entry)
        return {
            "success": _result_is_valid(name, result),
            "response": _format_response(name, result),
            "tool_calls": 1,
            "tool_log": tool_log,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": f"LLM dispatcher error: {type(exc).__name__}: {exc}",
            "tool_calls": len(tool_log),
            "tool_log": tool_log,
        }
