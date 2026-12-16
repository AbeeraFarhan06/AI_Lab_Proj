import math

from src.city_scheduler import calculate_city_route_costs
from src.llm import dispatcher
from src.oel_api import city, cost, plan
from src.scheduling import DEPOT


def test_plan_visits_every_goal_along_adjacent_free_cells():
    instance, grid, _ = city()
    start = tuple(instance["start"])
    goals = [tuple(stop) for stop in instance["delivery_stops"]]
    route = plan(start, goals)
    assert route[0] == start
    assert set(goals) <= set(route)
    for (r1, c1), (r2, c2) in zip(route, route[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1
        assert grid[r2, c2] >= 0


def test_cost_is_zero_on_same_cell_and_matches_csp_travel_costs():
    instance, grid, terrain = city()
    start = tuple(instance["start"])
    assert cost(start, start) == 0
    route_costs, _ = calculate_city_route_costs(instance, grid, terrain)
    places = {DEPOT: start}
    places.update({f"P{i}": tuple(s) for i, s in enumerate(instance["delivery_stops"], 1)})
    for (a, b), value in route_costs.items():
        assert math.isclose(cost(places[a], places[b]), value)


def test_offline_parser_reads_risk_evidence_and_priority_stop():
    risk = dispatcher.rule_arguments(
        "query_risk", "What is the probability of a delay on a rainy rush-hour day?")
    assert risk == {"evidence": {"weather": True, "rush_hour": True}}
    explain = dispatcher.rule_arguments(
        "query_risk", "How likely is a sensor outage given a delay and congestion?")
    assert explain["variable"] == "sensor_outage"
    assert explain["evidence"] == {"congestion": True, "delivery_delay": True}
    assert dispatcher.rule_arguments("plan_route", "Deliver stop 3 first")["first_stop"] == 3
    assert dispatcher.rule_tool("Deliver stop 3 first") == "plan_route"
    assert dispatcher.rule_tool("Is the east corridor risky now?") == "query_risk"


def test_dispatcher_falls_back_when_ollama_is_unreachable(monkeypatch):
    def offline(**kwargs):
        raise ConnectionError("Failed to connect to Ollama")
    monkeypatch.setattr(dispatcher.ollama, "chat", offline)
    result = dispatcher.dispatch_request("Reschedule the fleet with min-conflicts")
    assert result["llm_mode"] == "rule_based_fallback"
    assert result["tool_log"][0]["tool"] == "reschedule"
    assert result["tool_log"][0]["arguments"] == {"algorithm": "min_conflicts"}
    assert result["response"].startswith("[Offline rule-based mode")


def test_non_astar_planner_gets_forecast_only_policy():
    from src.slip_tactics import forecast_only_policy

    assert forecast_only_policy("escape", "bfs") == "two_turn"
    assert forecast_only_policy("combined", "ucs") == "two_turn"
    assert forecast_only_policy("detour", "greedy") == "one_turn"
    assert forecast_only_policy("escape", "astar") == "escape"
    assert forecast_only_policy("one_turn", "bfs") == "one_turn"
    assert forecast_only_policy(None, "bfs") is None
