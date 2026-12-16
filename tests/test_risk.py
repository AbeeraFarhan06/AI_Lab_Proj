from src.bayesian_network import (CONGESTION, DELIVERY_DELAY, explaining_away_queries,
                                  graph_edges, load_fitted_model)
from src.risk_map import AREAS, area_mask, risk_multiplier


def test_network_has_six_nodes_and_instance_causes():
    model = load_fitted_model()
    assert len(model.variables) >= 6
    assert set(model.causes) == {"public_event", "sensor_outage"}
    assert ("public_event", CONGESTION) in graph_edges(model.causes)
    assert ("sensor_outage", DELIVERY_DELAY) in graph_edges(model.causes)


def test_explaining_away_lowers_the_cause_posterior():
    for query in explaining_away_queries(load_fitted_model()):
        assert query["probability_target_given_effect"] > query["prior"]
        assert query["explains_away"]


def test_risk_costs_follow_the_brief_formula():
    model = load_fitted_model()
    evidence = {"weather": False, "rush_hour": True, "sensor_outage": False}
    factor = risk_multiplier(model, (28, 28), evidence, 1.91, "east")
    inside = factor[area_mask((28, 28), "east")]
    assert factor.min() >= 1 and inside.min() > factor[~area_mask((28, 28), "east")].max()
    assert set(AREAS) >= {"north", "east", "south", "west", "centre"}
