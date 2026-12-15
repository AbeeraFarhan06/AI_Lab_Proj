from types import SimpleNamespace

from src.llm import dispatcher
from src.llm.tools import TOOLS, query_risk


def test_dispatcher_exposes_only_project_tools():
    names = {entry["function"]["name"] for entry in TOOLS}
    assert names == {"plan_route", "simulate", "reschedule", "query_risk"}
    assert set(dispatcher.TOOL_FUNCTIONS) == names


def test_risk_arguments_reject_query_variable_as_evidence():
    valid, error = dispatcher.validate_tool_arguments(
        "query_risk",
        {"variable": "delivery_delay", "evidence": {"congestion": True}},
    )
    assert valid and error is None

    valid, error = dispatcher.validate_tool_arguments(
        "query_risk",
        {"variable": "delivery_delay", "evidence": {"delivery_delay": True}},
    )
    assert not valid
    assert "cannot also be evidence" in error


def test_risk_arguments_reject_non_boolean_evidence():
    valid, error = dispatcher.validate_tool_arguments(
        "query_risk", {"evidence": {"congestion": "yes"}}
    )
    assert not valid
    assert "true or false" in error


def test_risk_tool_uses_saved_model():
    result = query_risk(evidence={"congestion": True})
    assert result["success"]
    assert result["model_sample_count"] == 2000
    assert 0 <= result["probability"] <= 1


def test_dispatch_executes_validated_tool_and_returns_summary(monkeypatch):
    responses = iter((
        SimpleNamespace(message=SimpleNamespace(
            tool_calls=[], content='{"function":"query_risk"}',
        )),
        SimpleNamespace(message=SimpleNamespace(
            tool_calls=[], content='{"arguments":{"evidence":{"congestion":true}}}'
        )),
    ))
    monkeypatch.setattr(dispatcher.ollama, "chat", lambda **kwargs: next(responses))

    result = dispatcher.dispatch_request("What is delay risk with congestion?")

    assert result["success"]
    assert "probability of delivery_delay" in result["response"]
    assert result["tool_log"][0]["valid"]
    assert result["tool_log"][0]["result"]["success"]
