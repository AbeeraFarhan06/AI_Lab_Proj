"""LLM dispatcher for the control tower (Task 4, step 2).

Flow for one request
1. The local LLM (Qwen 3 4B through Ollama) reads the request and the four
   tool descriptions and returns JSON: {"tool": ..., "arguments": {...}}.
2. ``validate_tool_arguments`` checks the tool name, argument names, types
   and allowed values. An invalid call is sent back to the LLM once with the
   error; if it is still invalid, nothing runs.
3. ``ground_arguments`` removes values the request never stated (the LLM
   *invented* them); the tool then uses its default. Every removed value is
   logged.
4. A rule-based reading of the request gives a second opinion on the tool.
   It does not override the LLM; a disagreement is logged as a warning.
5. The tool runs and the answer is written from the tool's own numbers
   (template), so the reply cannot contain a number the tool did not return.

If Ollama is not reachable, a rule-based parser stands in and every answer is
labelled ``[Offline rule-based mode]``.
"""

from __future__ import annotations

import json
import math
import re

import ollama

from src.llm.tools import (CONFIGURATIONS, EVENTS, RISK_CAUSES, SLOTS, STOP_IDS,
                           TOOL_DESCRIPTIONS, TOOL_FUNCTIONS, VEHICLES)
from src.risk_map import AREAS

MODEL = "qwen3:4b"
RISK_VARIABLES = ("weather", "rush_hour", "congestion", *RISK_CAUSES, "delivery_delay")

TOOL_ARGUMENT_RULES = {
    "plan_route": {"stops", "first_stop", "risk_aware", "event_area", "weather", "rush_hour"},
    "simulate": {"configuration", "days", "seed", "rival"},
    "reschedule": {"algorithm", "event", "slot", "vehicle", "seed", "max_steps"},
    "query_risk": {"variable", "evidence", "area"},
}


class LLMUnavailable(RuntimeError):
    """The local Ollama server or the model cannot be reached."""


def ollama_available():
    try:
        ollama.show(MODEL)
        return True
    except Exception:
        return False


def _is_unavailable(exc):
    text = str(exc).lower()
    return (isinstance(exc, (ConnectionError, OSError))
            or getattr(exc, "status_code", None) == 404
            or "connect" in text or ("not found" in text and "model" in text))


def _chat_json(prompt):
    try:
        response = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}],
                               think=False, format="json",
                               options={"temperature": 0, "num_predict": 256})
    except Exception as exc:
        if _is_unavailable(exc):
            raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
        raise
    content = response.message.content or "{}"
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return {"_unparsed": content}
    return payload if isinstance(payload, dict) else {"_unparsed": content}


def _prompt(request, correction=None):
    tools = "\n".join(f"- {name}: {text}" for name, text in TOOL_DESCRIPTIONS.items())
    prompt = (
        "You are the dispatcher of a delivery control tower. Choose exactly one tool for the "
        "user's request and fill in its arguments.\n"
        f"Tools:\n{tools}\n"
        "Rules: include only arguments the request states or clearly implies; leave out "
        "everything else (the tool has defaults). Return JSON only: "
        '{"tool": "<name>", "arguments": {...}}.\n'
        f"Request: {request.strip()}"
    )
    if correction:
        prompt += f"\nYour previous answer was rejected: {correction} Correct it."
    return prompt


# --------------------------------------------------------------- validation
def validate_tool_arguments(name, arguments):
    """(True, None) or (False, reason). Runs before any tool executes."""
    if name not in TOOL_FUNCTIONS:
        return False, f"Unknown tool: {name!r}."
    if not isinstance(arguments, dict):
        return False, "Tool arguments must be an object."
    unexpected = set(arguments) - TOOL_ARGUMENT_RULES[name]
    if unexpected:
        return False, f"Unexpected arguments for {name}: {sorted(unexpected)}."

    def boolean(key):
        return key not in arguments or type(arguments[key]) is bool

    def stop(value):
        return type(value) is int and value in STOP_IDS

    if name == "plan_route":
        stops = arguments.get("stops")
        if stops is not None and (not isinstance(stops, list) or not stops
                                  or not all(stop(s) for s in stops)):
            return False, "stops must be a list of stop IDs from 1 to 5."
        if "first_stop" in arguments and not stop(arguments["first_stop"]):
            return False, "first_stop must be a stop ID from 1 to 5."
        if "event_area" in arguments and arguments["event_area"] not in AREAS:
            return False, f"event_area must be one of {', '.join(AREAS)}."
        for key in ("risk_aware", "weather", "rush_hour"):
            if not boolean(key):
                return False, f"{key} must be true or false."
    elif name == "simulate":
        if "configuration" in arguments and arguments["configuration"] not in CONFIGURATIONS:
            return False, "configuration must be C0, C1 or C2."
        if "days" in arguments and (type(arguments["days"]) is not int
                                    or not 1 <= arguments["days"] <= 10):
            return False, "days must be an integer from 1 to 10."
        if "seed" in arguments and (type(arguments["seed"]) is not int or arguments["seed"] < 0):
            return False, "seed must be a nonnegative integer."
        if not boolean("rival"):
            return False, "rival must be true or false."
    elif name == "reschedule":
        if arguments.get("algorithm", "backtracking") not in ("backtracking", "min_conflicts"):
            return False, "algorithm must be backtracking or min_conflicts."
        if arguments.get("event", "none") not in EVENTS:
            return False, f"event must be one of {', '.join(EVENTS)}."
        if "slot" in arguments and (type(arguments["slot"]) is not int
                                    or not 0 <= arguments["slot"] < SLOTS):
            return False, f"slot must be an integer from 0 to {SLOTS - 1}."
        if "vehicle" in arguments and (type(arguments["vehicle"]) is not int
                                       or not 0 <= arguments["vehicle"] < VEHICLES):
            return False, f"vehicle must be an integer from 0 to {VEHICLES - 1}."
        if "seed" in arguments and (type(arguments["seed"]) is not int or arguments["seed"] < 0):
            return False, "seed must be a nonnegative integer."
        if "max_steps" in arguments and (type(arguments["max_steps"]) is not int
                                         or not 1 <= arguments["max_steps"] <= 100000):
            return False, "max_steps must be an integer from 1 to 100000."
    else:
        variable = arguments.get("variable", "delivery_delay")
        if variable not in RISK_VARIABLES:
            return False, f"variable must be one of {', '.join(RISK_VARIABLES)}."
        evidence = arguments.get("evidence", {})
        if not isinstance(evidence, dict):
            return False, "evidence must be an object of true/false observations."
        unknown = set(evidence) - set(RISK_VARIABLES)
        if unknown:
            return False, f"Unknown evidence variables: {sorted(unknown)}."
        if variable in evidence:
            return False, "The query variable cannot also be evidence."
        if any(type(value) is not bool for value in evidence.values()):
            return False, "Evidence values must be true or false."
        if "area" in arguments and arguments["area"] not in AREAS:
            return False, f"area must be one of {', '.join(AREAS)}."
    return True, None


# ---------------------------------------------------------------- grounding
_AREA_WORDS = {area: rf"\b{area}\w*\b" for area in AREAS}
_AREA_WORDS["centre"] = r"\b(cent(?:re|er)|central|middle)\b"
_STOP = r"\b(?:stops?|parcels?|p)\s*#?\s*([1-9])\b"
_STOP_LIST = r"\b(?:stops?|parcels?)\s*#?\s*([1-9](?:\s*(?:,|and|&|or)\s*[1-9])*)"


def _stop_numbers(text):
    """Stop IDs named in the text, e.g. 'stops 2 and 3' -> {2, 3}."""
    found = {int(n) for n in re.findall(_STOP, text, re.I)}
    for group in re.findall(_STOP_LIST, text, re.I):
        found |= {int(n) for n in re.findall(r"[1-9]", group)}
    return found
_EVIDENCE = {
    "weather": (r"\b(rain\w*|storm\w*|bad weather|snow\w*|wet|weather)\b",
                r"\b(clear|sunny|dry|good weather|no rain)\b"),
    "rush_hour": (r"\brush[- ]?hours?\b|\bpeak\b", r"\boff[- ]peak\b|\bno rush\b|\bnot rush"),
    "congestion": (r"\b(congest\w*|traffic jams?|heavy traffic|traffic)\b",
                   r"\b(no congestion|light traffic|no traffic|not congested)\b"),
    "public_event": (r"\b(public event|event|concert|festival|match|crowd\w*|parade)\b",
                     r"\bno (public )?event\b"),
    "sensor_outage": (r"\bsensors?\b.{0,20}\b(out\w*|down|fail\w*|broke\w*)\b|\bsensor outage\b",
                      r"\bsensors? (?:are |is )?(?:fine|ok|working)\b"),
    "roadworks": (r"\broad ?works?\b|\bconstruction\b", r"\bno road ?works\b"),
    "driver_fatigue": (r"\b(tired|fatigue\w*|sleepy)\b", r"\bnot tired\b"),
    "vehicle_condition": (r"\b(poor condition|worn|old vehicle|vehicle condition)\b", r"\bgood condition\b"),
    "delivery_delay": (r"\b(delay\w*|late)\b", r"\b(no delay|on time|not delayed)\b"),
}
_EVENT_WORDS = {
    "vehicle_breakdown": r"\b(break ?downs?|broke(?:n)? down|breaks down|out of service|broken)\b",
    "depot_outage": r"\bdepot\b.{0,25}\b(outage|closed|shut|down|power)\b|\bdepot outage\b",
    "rival_swarm": r"\b(swarm|rivals?)\b",
}


def _mentions(pattern, text):
    return re.search(pattern, text, re.I) is not None


def _stated(name, key, value, request):
    """Whether the request states (or clearly implies) this argument value."""
    text = request.lower()
    numbers = {int(n) for n in re.findall(r"\b\d+\b", text)}
    if name == "plan_route":
        if key == "stops":
            return set(value) <= _stop_numbers(text) or _mentions(r"\ball\b", text)
        if key == "first_stop":
            return (_mentions(rf"\b(?:stop|parcel|p)\s*#?\s*{value}\b.{{0,30}}\b(first|before|priorit)", text)
                    or _mentions(rf"\b(first|before|priorit\w*)\b.{{0,30}}\b(?:stop|parcel|p)\s*#?\s*{value}\b", text))
        if key == "risk_aware":
            return _mentions(r"\b(risk\w*|safe\w*|avoid\w*|delay\w*)\b", text)
        if key == "event_area":
            return _mentions(_AREA_WORDS.get(value, r"(?!)"), text)
        if key in ("weather", "rush_hour"):
            return any(_mentions(p, text) for p in _EVIDENCE[key])
    if name == "simulate":
        if key == "configuration":
            return (_mentions(rf"\b{value.lower()}\b", text)
                    or (value == "C0" and _mentions(r"planner only|without (?:the )?(?:csp|schedul)", text))
                    or (value == "C1" and _mentions(r"\bcsp\b|with schedul", text))
                    or (value == "C2" and _mentions(r"risk[- ]aware|full system", text)))
        if key == "days":
            return value in numbers and _mentions(r"\bdays?\b", text) or (
                value == 1 and _mentions(r"\b(a|one|today'?s?|single) day\b|\btoday\b", text)) or (
                value == 7 and _mentions(r"\bweek\b", text))
        if key == "seed":
            return _mentions(r"\bseed\b", text) and value in numbers
        if key == "rival":
            return _mentions(r"\b(rival|intercept\w*)\b", text)
    if name == "reschedule":
        if key == "algorithm":
            return _mentions(r"min[- ]?conflicts?|local search" if value == "min_conflicts"
                             else r"backtrack\w*|mrv|forward[- ]check\w*", text)
        if key == "event":
            return value == "none" or _mentions(_EVENT_WORDS[value], text)
        if key == "slot":
            return value in numbers and _mentions(r"\b(slot|hour|at|from)\b", text)
        if key == "vehicle":
            return _mentions(rf"\b(?:vehicle|truck|van|v)\s*#?\s*{value}\b", text)
        if key in ("seed", "max_steps"):
            return value in numbers
    if name == "query_risk":
        if key == "variable":
            return value == "delivery_delay" or any(_mentions(p, text) for p in _EVIDENCE.get(value, ()))
        if key == "area":
            return _mentions(_AREA_WORDS.get(value, r"(?!)"), text)
    return False


def ground_arguments(name, arguments, request):
    """Split arguments into (kept, invented). Evidence is checked per variable."""
    kept, invented = {}, {}
    for key, value in arguments.items():
        if name == "query_risk" and key == "evidence" and isinstance(value, dict):
            # True needs a "yes" phrase, False a "no" phrase for that variable.
            good = {var: val for var, val in value.items()
                    if var in _EVIDENCE and type(val) is bool
                    and _mentions(_EVIDENCE[var][0 if val else 1], request)}
            for var, val in value.items():
                if var not in good:
                    invented[f"evidence.{var}"] = val
            kept["evidence"] = good
        elif _stated(name, key, value, request):
            kept[key] = value
        else:
            invented[key] = value
    return kept, invented


# --------------------------------------------------- rule-based second view
def rule_tool(request):
    text = request.lower()
    if _mentions(r"\b(reschedul\w*|re-?plan the (?:day|schedule)|schedule|reassign|assign)\b", text) or (
            _mentions(r"\b(break ?down|broke(?:n)? down|depot)\b", text)
            and _mentions(r"\b(fix|redo|replan|plan|adjust)\b", text)):
        return "reschedule"
    if _mentions(r"\b(probability|chance|likely|likelihood|risk\w*|safe)\b", text) and not _mentions(
            r"\broute\b", text):
        return "query_risk"
    if _mentions(r"\b(simulat\w*|c[0-2]|run (?:the |today'?s? |a )?(?:day|deliveries|week)|"
                 r"how many .* (?:late|on time)|on[- ]time rate)\b|\b\d+\s*days?\b", text):
        return "simulate"
    if _mentions(r"\b(route|path|way|deliver|visit|drive|go)\b", text):
        return "plan_route"
    return None


def rule_arguments(name, request):
    """Offline reading of the arguments (only used without Ollama)."""
    text = request.lower()
    args = {}
    if name == "plan_route":
        stops = sorted(n for n in _stop_numbers(text) if n in STOP_IDS)
        first = re.search(rf"{_STOP}.{{0,30}}\b(first|before|priorit)", text) or re.search(
            rf"\b(first|before|priorit\w*)\b.{{0,30}}{_STOP}", text)
        if first:
            number = int(next(g for g in first.groups() if g and g.isdigit()))
            args["first_stop"] = number
        if stops and (not first or len(stops) > 1):
            args["stops"] = stops
        for area, pattern in _AREA_WORDS.items():
            if _mentions(pattern, text):
                args["event_area"] = area
        for key in ("weather", "rush_hour"):
            if _mentions(_EVIDENCE[key][0], text):
                args[key] = True
    elif name == "simulate":
        config = re.search(r"\bc([0-2])\b", text)
        if config:
            args["configuration"] = f"C{config.group(1)}"
        days = re.search(r"\b(\d+)\s*days?\b", text)
        if days and 1 <= int(days.group(1)) <= 10:
            args["days"] = int(days.group(1))
        if _mentions(r"\bwithout (?:the )?rival|\bno rival|rival off\b", text):
            args["rival"] = False
    elif name == "reschedule":
        if _mentions(r"min[- ]?conflicts?|local search", text):
            args["algorithm"] = "min_conflicts"
        for event, pattern in _EVENT_WORDS.items():
            if _mentions(pattern, text):
                args["event"] = event
                break
        slot = re.search(r"\bslot\s*(\d+)", text)
        if slot and int(slot.group(1)) < SLOTS:
            args["slot"] = int(slot.group(1))
        vehicle = re.search(r"\b(?:vehicle|truck|van|v)\s*#?\s*(\d)\b", text)
        if vehicle and int(vehicle.group(1)) < VEHICLES:
            args["vehicle"] = int(vehicle.group(1))
    else:
        # "How likely is X given Y and Z?": X before the condition word, Y/Z after.
        split = re.search(r"\b(given|if|when|with|after|assuming|on an?|during)\b", text)
        question, conditions = (text[:split.start()], text[split.start():]) if split else ("", text)
        variable = next((var for var in RISK_VARIABLES if var != "delivery_delay"
                         and _mentions(_EVIDENCE[var][0], question)), "delivery_delay")
        if variable != "delivery_delay":
            args["variable"] = variable
        evidence = {}
        for var, (positive, negative) in _EVIDENCE.items():
            if var not in RISK_VARIABLES or var == variable:
                continue
            if _mentions(negative, conditions):
                evidence[var] = False
            elif _mentions(positive, conditions):
                evidence[var] = True
        args["evidence"] = evidence
        for area, pattern in _AREA_WORDS.items():
            if _mentions(pattern, text):
                args["area"] = area
    return args


# ----------------------------------------------------------------- answers
def format_response(name, result):
    if not isinstance(result, dict) or not result.get("success") and "error" in result:
        return f"The tool could not answer: {result.get('error', 'unknown error')}"
    if name == "plan_route":
        if not result["success"]:
            return f"No route was found (planner status {result['status']})."
        changed = " The risk-aware costs changed the route." if result["route_changed_by_risk"] else ""
        return (f"Route from the depot visiting stops {result['visit_order']} "
                f"({result['moves']} moves, travel cost {result['travel_cost']:.0f}; "
                f"planner cost {result['planner_cost']:.1f}).{changed}")
    if name == "simulate":
        return (f"{result['configuration']} over {result['days']} day(s): "
                f"{result['parcels_on_time']}/{result['parcels_total']} parcels on time "
                f"({result['on_time_rate']:.1%}), route cost {result['route_cost']:.0f}, "
                f"{result['rival_interceptions']} rival interception(s), "
                f"{result['reschedules']} reschedule(s).")
    if name == "reschedule":
        event = "" if result["event"] == "none" else f" after {result['event'].replace('_', ' ')}"
        if not result["success"]:
            return (f"No complete schedule{event} from slot {result['from_slot']} "
                    f"({result['algorithm']}).")
        late = result.get("deferred") or []
        late_text = (f" {len(late)} parcel(s) cannot go on time (their window has no open slot "
                     f"left) and wait until the end of the day." if late else "")
        return (f"Schedule{event} from slot {result['from_slot']} with {result['algorithm']}: "
                f"{result['assignment_count']}/{result['expected_parcel_count']} schedulable parcels in "
                f"{result['trips']} trips, {result['violations']} violations, "
                f"{result['assignments_tried']} assignments tried.{late_text}")
    text = (f"P({result['variable']} = true | {result['evidence'] or 'no evidence'}) = "
            f"{result['percentage']:.1f}% (network learned from {result['model_sample_count']} "
            f"simulator runs).")
    if result.get("area"):
        risk = result["area_risk"]
        text += (f" {result['area'].title()} area: {risk['without_event']:.1%} delay risk with "
                 f"no public event there, {risk['with_public_event']:.1%} if there is one.")
    return text


# ----------------------------------------------------------------- dispatch
def _read_call(payload):
    """Tool name and arguments from the LLM's JSON. A null argument means
    "not given" (small models often write "first_stop": null), so it is
    dropped and the tool's default applies."""
    name = payload.get("tool", payload.get("name", payload.get("function")))
    arguments = payload.get("arguments", payload.get("args", {}))
    if isinstance(arguments, dict):
        arguments = {key: value for key, value in arguments.items() if value is not None}
    return name, arguments


def dispatch_request(user_request, **_ignored):
    """Choose, validate, ground and execute one tool for a plain-language request."""
    if not isinstance(user_request, str) or not user_request.strip():
        return {"success": False, "error": "Please provide a nonempty request.", "tool_log": []}
    entry = {"request": user_request, "llm_mode": f"ollama:{MODEL}"}
    try:
        try:
            payload = _chat_json(_prompt(user_request))
            entry["llm_raw"] = payload
            name, arguments = _read_call(payload)
            entry["llm_tool"], entry["llm_arguments"] = name, arguments
            valid, error = validate_tool_arguments(name, arguments)
            entry["first_attempt_error"] = error
            if not valid:
                payload = _chat_json(_prompt(user_request, correction=error))
                name, arguments = _read_call(payload)
                entry["llm_retry"] = payload
                valid, error = validate_tool_arguments(name, arguments)
        except LLMUnavailable as exc:
            entry["llm_mode"] = "rule_based_fallback"
            entry["fallback_reason"] = str(exc)
            name = rule_tool(user_request) or "query_risk"
            arguments = rule_arguments(name, user_request)
            entry["llm_tool"], entry["llm_arguments"] = None, None
            valid, error = validate_tool_arguments(name, arguments)
        entry["tool"] = name
        entry["valid"] = valid
        if not valid:
            entry["validation_error"] = error
            entry["arguments"] = arguments
            return {"success": False, "error": f"Tool call rejected: {error}",
                    "llm_mode": entry["llm_mode"], "tool_log": [entry]}
        kept, invented = ground_arguments(name, arguments, user_request)
        entry["arguments"] = kept
        entry["ungrounded_values_removed"] = invented
        second = rule_tool(user_request)
        entry["rule_tool"] = second
        entry["tool_disagreement"] = bool(second and second != name)
        result = TOOL_FUNCTIONS[name](**kept)
        entry["result"] = result
        response = format_response(name, result)
        notes = []
        if invented:
            notes.append("Removed value(s) the request did not state: "
                         + ", ".join(f"{k}={v}" for k, v in invented.items()) + ".")
        if entry["tool_disagreement"]:
            notes.append(f"Check: the request reads like a {second} request, but the LLM chose {name}.")
        if notes:
            response += "\n" + " ".join(notes)
        if entry["llm_mode"] == "rule_based_fallback":
            response = "[Offline rule-based mode: Ollama not reachable] " + response
        return {"success": bool(result.get("success")), "response": response,
                "llm_mode": entry["llm_mode"], "tool_calls": 1, "tool_log": [entry]}
    except Exception as exc:                      # never crash the dashboard
        entry["error"] = f"{type(exc).__name__}: {exc}"
        return {"success": False, "error": f"Dispatcher error: {entry['error']}",
                "llm_mode": entry["llm_mode"], "tool_log": [entry]}


def explain_failure(algorithm=None, episode=None, settings=None, *, short=False):
    """Short reason for a failed run (used by the dashboard)."""
    reason = str((episode or {}).get("reason", "unknown")).replace("_", " ")
    return f"the run ended with '{reason}'."
