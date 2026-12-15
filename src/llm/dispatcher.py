"""Local Qwen dispatcher for the smart-city delivery control tower."""

import json
import math
import re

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
from src.slip_tactics import POLICIES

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
        "optional": {
            "algorithm", "heuristic", "seed", "max_steps", "first_stop", "slip",
            "rival_period", "stop_change", "planning_max_expansions",
            "planning_max_seconds", "fog", "tolls", "fragile", "fragile_stop_id",
            "rival", "policy",
        },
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
    request = user_request.strip()
    if re.search(r"\b(reschedul\w*|reassign|assign parcels|fleet schedule|vehicle time slots?)\b", request, re.I):
        return "reschedule"
    if re.search(r"\b(route|path|way to|find a way)\b", request, re.I) and re.search(
        r"\b(plan|find|route|path|shortest|cheapest)\b", request, re.I
    ) and not re.search(r"\b(run|simulate|deliver|execute)\b", request, re.I):
        return "plan_route"
    if re.search(r"\b(deliver|delivery|run|simulate|execute|complete the run)\b", request, re.I) and re.search(
        r"\bP\s*[1-5]\b", user_request, re.I
    ) and re.search(r"\b(first|before|prioriti[sz]e|priority)\b", user_request, re.I):
        return "simulate"
    if re.search(r"\b(probability|chance|likelihood|risk|how likely)\b", request, re.I):
        return "query_risk"
    if re.search(r"\b(run|simulate|deliver|delivery|execute|complete)\b", request, re.I):
        return "simulate"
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
        "Requests to deliver a particular parcel/stop first (for example P2) are simulate, "
        "and the stop ID should be supplied as first_stop. Return JSON with key function only. User request: " + user_request.strip()
    )
    payload = _chat_json(prompt, num_predict=64)
    selected = payload.get("function", payload.get("name", payload.get("tool")))
    if selected in TOOL_FUNCTIONS:
        return selected
    if re.search(r"\b(schedule|assign parcels|reassign)\b", request, re.I):
        return "reschedule"
    if re.search(r"\b(route|path|way)\b", request, re.I):
        return "plan_route"
    if re.search(r"\b(deliver|delivery|run|simulate|execute)\b", request, re.I):
        return "simulate"
    if re.search(r"\b(risk|probability|chance|likelihood)\b", request, re.I):
        return "query_risk"
    return selected


def _argument_prompt(name, user_request, correction=None, defaults=None):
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
            "and max_steps 1-500; optional first_stop is a parcel ID from 1 to 5 that must "
            "be delivered before the others; slip is a probability from 0 to 1; rival_period, "
            "planning_max_expansions, and planning_max_seconds are positive limits; stop_change "
            "is [stop_id,row,column]; fog, tolls, fragile, and rival are booleans; "
            "fragile_stop_id is 1 to 5; policy is one of "
            f"{', '.join(POLICIES)}. If provided, preserve any current dashboard defaults "
            "unless the user asks to change them."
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
    if name == "simulate" and isinstance(defaults, dict):
        prompt += (" Current dashboard settings are "
                   + json.dumps(defaults, ensure_ascii=False, default=str)
                   + ". Return only settings changed or requested by the user; leave "
                     "all unspecified settings out of the arguments.")
    if correction:
        prompt += f" Correction: {correction}"
    return prompt


def _simulation_request_overrides(user_request):
    """Reliably read explicit dashboard changes from a delivery command."""
    request = user_request.lower()
    values = {}

    for key, words in {
        "fog": "fog",
        "tolls": "tolls?",
        "fragile": r"fragile(?: parcel)?",
        # The dashboard labels this switch "Interceptor", while users often
        # say intercept/interception in a command.
        "rival": r"intercept(?:or|ion)?|rival",
    }.items():
        name = words
        explicit = re.search(
            rf"(?:\b(?:turn|switch|set|keep|enable|disable)\b.{{0,18}})?\b{name}\b"
            rf".{{0,18}}\b(on|off|enabled?|disabled?|true|false)\b|"
            rf"\b(no|without|disable|turn off|switch off)\b.{{0,80}}\b{name}\b|"
            rf"\b(enable|turn on|switch on)\b.{{0,12}}\b{name}\b",
            request,
        )
        if explicit:
            text = explicit.group(0)
            values[key] = not bool(re.search(r"\b(off|disabled?|false|no|without)\b", text))
        elif re.search(rf"\b{name}\b", request):
            # A bare mention in an instruction such as "deliver with fog" or
            # "enable the interceptor" means turn the option on unless the
            # command explicitly disables or removes it.
            nearby = request[max(0, request.find(re.search(rf"\b{name}\b", request).group(0)) - 18):]
            values[key] = not bool(re.search(
                rf"\b(?:no|without|disable|turn off|switch off|remove|avoid)\b.{{0,80}}\b{name}\b",
                nearby,
            ))

    match = re.search(
        r"\bslip(?: probability| rate)?\s*(?:to|of|=|at)?\s*"
        r"(\d+(?:\.\d+)?)\s*(%|percent)?(?![\w.])",
        request,
    )
    if match:
        slip = float(match.group(1))
        values["slip"] = slip / 100 if match.group(2) else slip
    for key, pattern in (
        ("seed", r"\bseed\s*(?:to|=)?\s*(\d[\d,]*)\b"),
        ("rival_period", r"\b(?:rival|intercept(?:or|ion)?)(?: move)? (?:interval|period)\s*(?:to|=)?\s*(\d[\d,]*)\b"),
        ("planning_max_expansions", r"\b(?:max states|maximum states|search states|expansion limit)\s*(?:to|=)?\s*(\d[\d,]*)\b"),
        ("planning_max_seconds", r"\b(?:search time|planning time|time limit)\s*(?:to|=)?\s*(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)?\b"),
        ("max_steps", r"\b(?:max(?:imum)? steps?|step limit)\s*(?:to|=)?\s*(\d[\d,]*)\b"),
    ):
        match = re.search(pattern, request)
        if match:
            raw = match.group(1)
            values[key] = float(raw) if key == "planning_max_seconds" else int(raw.replace(",", ""))

    target = re.search(r"\bP\s*([1-5])\b.{0,50}\b(first|before|prioriti[sz]e|priority)\b|"
                       r"\b(first|before|prioriti[sz]e|priority)\b.{0,50}\bP\s*([1-5])\b",
                       user_request, re.I)
    if target:
        values["first_stop"] = int(target.group(1) or target.group(4))

    fragile_stop = re.search(r"\bfragile(?: parcel)?(?: stop)?\s*(?:to|at|=)?\s*P?([1-5])\b", request)
    if fragile_stop:
        values["fragile_stop_id"] = int(fragile_stop.group(1))
        if re.search(r"\b(make|mark|set|enable|turn on)\b.{0,30}\bfragile\b", request):
            values["fragile"] = True
    fragile_before_id = re.search(
        r"\bp\s*([1-5])\b.{0,25}\bfragile\b|\bfragile\b.{0,25}\bp\s*([1-5])\b",
        request,
    )
    if fragile_before_id and re.search(r"\b(make|mark|set|enable|turn on)\b", request):
        values["fragile_stop_id"] = int(fragile_before_id.group(1) or fragile_before_id.group(2))
        values["fragile"] = True

    move = re.search(r"\b(?:move|change|set)\s+(?:delivery\s+)?stop\s*([1-5])\s*(?:to|at)\s*\(?\s*(\d+)\s*,\s*(\d+)\s*\)?", request)
    if move:
        values["stop_change"] = [int(move.group(i)) for i in (1, 2, 3)]

    for policy, patterns in {
        "combined": (r"two[- ]turn.{0,30}detour", r"two turns.{0,30}detour"),
        "escape": (r"escape when stalled", r"detour when stalled", r"stalled.*detour"),
        "detour": (r"one[- ]turn.{0,30}detour", r"detour(?:s)? enabled", r"use detours"),
        "two_turn": (r"two[- ]turn forecast", r"two turn forecast", r"2[- ]turn forecast"),
        "one_turn": (r"one[- ]turn forecast", r"one turn forecast", r"forecast only"),
    }.items():
        if any(re.search(pattern, request) for pattern in patterns):
            values["policy"] = policy
            break

    algorithms = (
        ("weighted_astar", r"weighted\s*a\s*\*|weighted a-star"),
        ("astar", r"a\s*\*|a-star|astar"),
        ("bfs", r"\bbfs\b|breadth[- ]first"),
        ("ucs", r"\bucs\b|uniform[- ]cost"),
        ("ids", r"\bids\b|iterative deepening"),
        ("dls", r"\bdls\b|depth[- ]limited"),
        ("greedy", r"\bgreedy\b"),
    )
    for algorithm, pattern in algorithms:
        if re.search(pattern, request):
            values["algorithm"] = algorithm
            break
    if re.search(r"\bcustom\b.{0,24}\bno (?:fragile )?protection\b", request):
        values["heuristic"] = "custom_no_protection"
    for heuristic in HEURISTIC_NAMES:
        if "heuristic" in values:
            break
        if re.search(rf"\b{re.escape(heuristic.replace('_', ' '))}\b", request):
            values["heuristic"] = heuristic
            break
    return values


def _extract_arguments(name, user_request, correction=None, defaults=None):
    payload = _chat_json(_argument_prompt(name, user_request, correction, defaults), num_predict=384)
    if isinstance(payload, dict):
        # Models may return the common function-calling envelope even though
        # this dispatcher asks for a plain {"arguments": {...}} object.
        arguments = payload.get("arguments", payload.get("args", payload))
    else:
        arguments = payload
    if not isinstance(arguments, dict):
        return arguments
    if name == "simulate" and isinstance(arguments, dict):
        allowed = TOOL_ARGUMENT_RULES["simulate"]["required"] | TOOL_ARGUMENT_RULES["simulate"]["optional"]
        # Small local models sometimes echo prompt context alongside the tool
        # fields. Keep only the simulator's declared arguments before validation.
        arguments = {key: value for key, value in arguments.items()
                     if key in allowed and value is not None}
        overrides = _simulation_request_overrides(user_request)
        arguments.update(overrides)
        if isinstance(defaults, dict):
            # Preserve the visible dashboard values unless the request names
            # that setting. This prevents Qwen's generic defaults from
            # replacing a user's selected settings.
            mentioned = {
                "algorithm": r"\b(?:algorithm|astar|a\s*\*|a-star|bfs|breadth[- ]first|ucs|uniform[- ]cost|"
                             r"ids|iterative deepening|dls|depth[- ]limited|greedy|weighted a)\b",
                "heuristic": r"\b(?:heuristic|custom|manhattan|farthest|mst|zero)\b",
                "seed": r"\bseed\b",
                "max_steps": r"\b(?:max(?:imum)? steps?|step limit)\b",
            }
            for key in ("slip", "rival_period", "stop_change", "planning_max_expansions",
                        "planning_max_seconds", "fog", "tolls", "fragile", "fragile_stop_id",
                        "rival", "policy", "first_stop"):
                mentioned[key] = {
                    "slip": r"\bslip\b",
                    "rival_period": r"\b(?:rival|intercept(?:or|ion)?)\b.{0,25}\b(?:interval|period|every)\b",
                    "stop_change": r"\b(?:move|change|relocate|set)\b.{0,20}\bstop\b",
                    "planning_max_expansions": r"\b(?:max states|maximum states|search states|expansion limit)\b",
                    "planning_max_seconds": r"\b(?:search time|planning time|time limit)\b",
                    "fog": r"\bfog\b",
                    "tolls": r"\btolls?\b",
                    "fragile": r"\bfragile\b",
                    "fragile_stop_id": r"\bfragile\b.{0,20}\b(?:stop|parcel|p[1-5])\b|\bp[1-5]\b.{0,20}\bfragile\b",
                    "rival": r"\b(?:rival|intercept(?:or|ion)?)\b",
                    "policy": r"\b(?:policy|strategy|forecast|detour|stalled|one[- ]turn|two[- ]turn)\b",
                    "first_stop": r"\bp[1-5]\b.{0,25}\b(?:first|before|prioriti[sz]e)\b|"
                                 r"\b(?:first|before|prioriti[sz]e)\b.{0,25}\bp[1-5]\b",
                }[key]
            arguments = {key: value for key, value in arguments.items()
                         if key not in defaults or key in overrides
                         or re.search(mentioned.get(key, r"(?!)"), user_request, re.I)}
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

    if "first_stop" in arguments:
        stop = arguments["first_stop"]
        if name != "simulate" or type(stop) is not int or not 1 <= stop <= 5:
            return False, "first_stop must be a parcel ID from 1 to 5."

    if name == "simulate":
        probability = arguments.get("slip")
        if probability is not None and (not isinstance(probability, (int, float))
                or isinstance(probability, bool) or not math.isfinite(probability)
                or not 0 <= probability <= 1):
            return False, "slip must be a finite probability from 0 to 1."
        for key in ("rival_period", "planning_max_expansions"):
            value = arguments.get(key)
            if value is not None and (type(value) is not int or value < 1):
                return False, f"{key} must be a positive integer."
        seconds = arguments.get("planning_max_seconds")
        if seconds is not None and (not isinstance(seconds, (int, float))
                or isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0):
            return False, "planning_max_seconds must be positive and finite."
        for key in ("fog", "tolls", "fragile", "rival"):
            if key in arguments and type(arguments[key]) is not bool:
                return False, f"{key} must be true or false."
        if "fragile_stop_id" in arguments:
            stop = arguments["fragile_stop_id"]
            if type(stop) is not int or not 1 <= stop <= 5:
                return False, "fragile_stop_id must be a parcel ID from 1 to 5."
        if arguments.get("stop_change") is not None:
            stop = arguments["stop_change"]
            if (not isinstance(stop, (list, tuple)) or len(stop) != 3
                    or any(type(value) is not int for value in stop)
                    or not 1 <= stop[0] <= 5 or not 0 <= stop[1] < 28
                    or not 0 <= stop[2] < 28):
                return False, "stop_change must be [stop_id, row, column] within the 28x28 city."
        if "policy" in arguments and arguments["policy"] not in POLICIES:
            return False, f"policy must be one of {', '.join(POLICIES)}."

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
        first_stop = result.get("first_stop")
        priority = f"; P{first_stop} was prioritized first" if first_stop else ""
        return (
            f"{outcome}: simulator status {episode.get('status')} "
            f"({episode.get('reason')}); {episode.get('steps')} steps, seed {result.get('seed')}{priority}."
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


def dispatch_request(user_request, max_tool_calls=5, *, defaults=None):
    """Classify a request, extract arguments, validate, and execute one project tool."""
    if not isinstance(user_request, str) or not user_request.strip():
        return {"success": False, "error": "Please provide a nonempty request."}
    if type(max_tool_calls) is not int or not 1 <= max_tool_calls <= 10:
        return {"success": False, "error": "max_tool_calls must be from 1 to 10."}

    tool_log = []
    try:
        name = _classify_request(user_request)
        arguments = _extract_arguments(name, user_request, defaults=defaults)
        if name == "simulate" and isinstance(defaults, dict):
            arguments = {**defaults, **arguments}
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
                defaults=defaults,
            )
            if name == "simulate" and isinstance(defaults, dict):
                arguments = {**defaults, **arguments}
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
