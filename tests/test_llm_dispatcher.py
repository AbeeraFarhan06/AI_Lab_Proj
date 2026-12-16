import json
from types import SimpleNamespace

from src.llm import dispatcher
from src.llm.tools import TOOLS, query_risk


def _llm(monkeypatch, *payloads):
    replies = iter(json.dumps(payload) for payload in payloads)
    monkeypatch.setattr(dispatcher.ollama, "chat",
                        lambda **kwargs: SimpleNamespace(message=SimpleNamespace(content=next(replies))))


def test_dispatcher_exposes_only_the_four_project_tools():
    names = {entry["function"]["name"] for entry in TOOLS}
    assert names == {"plan_route", "simulate", "reschedule", "query_risk"}
    assert set(dispatcher.TOOL_ARGUMENT_RULES) == names


def test_validation_rejects_bad_values_before_execution():
    assert dispatcher.validate_tool_arguments("plan_route", {"first_stop": 3}) == (True, None)
    assert not dispatcher.validate_tool_arguments("plan_route", {"first_stop": 9})[0]
    assert not dispatcher.validate_tool_arguments("query_risk", {"evidence": {"congestion": "yes"}})[0]
    assert not dispatcher.validate_tool_arguments(
        "query_risk", {"variable": "delivery_delay", "evidence": {"delivery_delay": True}})[0]
    assert not dispatcher.validate_tool_arguments("reschedule", {"event": "meteor"})[0]
    assert not dispatcher.validate_tool_arguments("simulate", {"area": "east"})[0]
    assert not dispatcher.validate_tool_arguments("fly_drone", {})[0]


def test_invented_values_are_removed_and_logged(monkeypatch):
    _llm(monkeypatch, {"tool": "plan_route",
                       "arguments": {"first_stop": 3, "weather": True, "rush_hour": True}})
    result = dispatcher.dispatch_request("Deliver stop 3 first")
    entry = result["tool_log"][0]
    assert entry["arguments"] == {"first_stop": 3}
    assert entry["ungrounded_values_removed"] == {"weather": True, "rush_hour": True}
    assert result["tool_log"][0]["result"]["visit_order"][0] == 3


def test_wrong_tool_with_invalid_arguments_is_sent_back_once(monkeypatch):
    _llm(monkeypatch, {"tool": "simulate", "arguments": {"area": "east"}},
         {"tool": "query_risk", "arguments": {"area": "east"}})
    result = dispatcher.dispatch_request("Is the east corridor risky now?")
    entry = result["tool_log"][0]
    assert entry["llm_tool"] == "simulate" and entry["tool"] == "query_risk"
    assert "Unexpected arguments" in entry["first_attempt_error"]
    assert result["success"] and "East area" in result["response"]


def test_risk_tool_uses_saved_model():
    result = query_risk(evidence={"congestion": True})
    assert result["success"]
    assert result["model_sample_count"] == 2000
    assert 0 <= result["probability"] <= 1


def test_null_arguments_count_as_not_given(monkeypatch):
    from src.llm import dispatcher
    reply = {"tool": "plan_route", "arguments": {"stops": [1, 2, 3, 4, 5], "first_stop": None,
             "risk_aware": True, "event_area": None, "weather": True, "rush_hour": True}}
    monkeypatch.setattr(dispatcher, "_chat_json", lambda prompt: reply)
    result = dispatcher.dispatch_request("It is raining and it is rush hour. Plan a route to all stops")
    assert result["success"], result
    entry = result["tool_log"][0]
    assert "first_stop" not in entry["arguments"] and entry["first_attempt_error"] is None
