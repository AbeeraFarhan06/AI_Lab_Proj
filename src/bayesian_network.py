"""Learn and query a delivery-delay Bayesian network from seeded simulations.

The binary variables are weather, rush hour, congestion, the two risk causes
selected in project_settings.json, and delivery delay. Training observations
come from the project's delivery simulator. Scenario-generation rates and the
deadline used to label a delayed delivery are documented assumptions, not
measurements of a real city.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import random
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from src.branding import team_stamp
from src.config import load_rules
from src.delivery import DeliveryProblem
from src.search import plan_route
from src.simulator import simulate_episode
from src.world import ROOT, load_instance


SETTINGS_PATH = ROOT / "config" / "project_settings.json"
OBSERVATIONS_PATH = ROOT / "results" / "data" / "bayesian_observations.csv"
MODEL_PATH = ROOT / "results" / "data" / "bayesian_cpt.json"
EVALUATION_PATH = ROOT / "results" / "experiments" / "bayesian_inference.json"
GRAPH_PATH = ROOT / "results" / "figures" / "bayesian_network.png"

WEATHER = "weather"
RUSH_HOUR = "rush_hour"
CONGESTION = "congestion"
DELIVERY_DELAY = "delivery_delay"

# Reproducible scenario-generation assumptions. They are documented with the
# generated observations and should be replaced by measured frequencies if
# real simulator telemetry becomes available.
WEATHER_RATE = 0.25
RUSH_HOUR_RATE = 0.35
CONGESTION_BASE_RATE = 0.08
CONGESTION_WEATHER_EFFECT = 0.20
CONGESTION_RUSH_EFFECT = 0.40
CAUSE_BASE_RATES = {
    "vehicle_breakdown": 0.04,
    "road_closure": 0.04,
    "equipment_failure": 0.035,
    "power_outage": 0.025,
}
LAPLACE_ALPHA = 1.0
SIMULATION_ASSUMPTIONS = {
    "weather_probability": WEATHER_RATE,
    "rush_hour_probability": RUSH_HOUR_RATE,
    "congestion_probability": (
        "min(0.95, 0.08 + 0.20 * weather + 0.40 * rush_hour)"
    ),
    "risk_cause_probabilities": CAUSE_BASE_RATES,
    "weather_effect": "Adds 0.15 to simulator slip probability, capped at 0.65.",
    "traffic_wait_probability": (
        "min(0.80, 0.02 + 0.12 * rush_hour + 0.35 * congestion)"
    ),
    "delay_label": (
        "Simulator status is not win, or elapsed steps exceed max(baseline + 10, "
        "ceil(1.35 * baseline))."
    ),
}


def load_project_settings(path=SETTINGS_PATH):
    """Load project settings and ensure they refer to the preserved city."""
    from src.project_instance import validate_project_settings

    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    instance, _, _ = load_instance()
    validate_project_settings(settings, instance)
    return settings


def risk_causes(settings=None):
    settings = load_project_settings() if settings is None else settings
    causes = tuple(settings["project"]["risk"]["additional_causes"])
    if len(causes) != 2 or len(set(causes)) != 2:
        raise ValueError("The Bayesian network requires the two configured risk causes.")
    if any(not isinstance(cause, str) or not cause for cause in causes):
        raise ValueError("Risk-cause names must be nonempty strings.")
    reserved = {WEATHER, RUSH_HOUR, CONGESTION, DELIVERY_DELAY}
    if reserved.intersection(causes):
        raise ValueError("Configured risk causes conflict with built-in network variables.")
    return causes


def variables_for(causes):
    return (WEATHER, RUSH_HOUR, CONGESTION, *causes, DELIVERY_DELAY)


def graph_edges(causes):
    """Return the acyclic causal graph, in stable parent-ordering order."""
    if len(causes) != 2 or len(set(causes)) != 2:
        raise ValueError("Exactly two distinct risk causes are required.")
    return (
        (WEATHER, CONGESTION),
        (RUSH_HOUR, CONGESTION),
        (WEATHER, DELIVERY_DELAY),
        (RUSH_HOUR, DELIVERY_DELAY),
        (CONGESTION, DELIVERY_DELAY),
        (causes[0], DELIVERY_DELAY),
        (causes[1], DELIVERY_DELAY),
    )


def parents_for(causes):
    parents = {variable: [] for variable in variables_for(causes)}
    for parent, child in graph_edges(causes):
        parents[child].append(parent)
    return parents


def _binary(value, variable):
    if value in (False, 0):
        return False
    if value in (True, 1):
        return True
    raise ValueError(f"{variable} must be a binary boolean or 0/1 value.")


def _validated_observation(row, variables):
    missing = set(variables) - set(row)
    if missing:
        raise ValueError(f"Observation is missing variables: {sorted(missing)}")
    return {variable: _binary(row[variable], variable) for variable in variables}


@dataclass(frozen=True)
class FittedBayesianNetwork:
    """Binary network with CPTs estimated by frequency counts."""

    causes: tuple[str, str]
    cpts: dict[str, dict[tuple[bool, ...], tuple[float, float]]]
    counts: dict[str, dict[tuple[bool, ...], tuple[int, int]]]
    sample_count: int
    smoothing_alpha: float

    @property
    def variables(self):
        return variables_for(self.causes)

    @property
    def parents(self):
        return parents_for(self.causes)


def estimate_cpts(observations, causes, alpha=LAPLACE_ALPHA):
    """Estimate every binary CPT with counts and symmetric Laplace smoothing."""
    causes = tuple(causes)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number.")
    variables = variables_for(causes)
    parents = parents_for(causes)
    raw_counts = {
        variable: defaultdict(lambda: [0, 0])
        for variable in variables
    }
    sample_count = 0
    for row in observations:
        record = _validated_observation(row, variables)
        sample_count += 1
        for variable in variables:
            parent_config = tuple(record[parent] for parent in parents[variable])
            raw_counts[variable][parent_config][int(record[variable])] += 1
    if sample_count == 0:
        raise ValueError("At least one observation is required to estimate CPTs.")

    cpts = {}
    counts = {}
    for variable in variables:
        configs = itertools.product((False, True), repeat=len(parents[variable]))
        cpts[variable] = {}
        counts[variable] = {}
        for config in configs:
            n0, n1 = raw_counts[variable][config]
            denominator = n0 + n1 + 2 * alpha
            p0 = (n0 + alpha) / denominator
            p1 = (n1 + alpha) / denominator
            cpts[variable][config] = (p0, p1)
            counts[variable][config] = (n0, n1)

    return FittedBayesianNetwork(
        causes=causes,
        cpts=cpts,
        counts=counts,
        sample_count=sample_count,
        smoothing_alpha=float(alpha),
    )


def _require_pgmpy():
    try:
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.inference import VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork
    except ImportError as exc:
        raise RuntimeError(
            "pgmpy is required for exact inference. Install project requirements first."
        ) from exc
    return DiscreteBayesianNetwork, TabularCPD, VariableElimination


def build_pgmpy_model(fitted):
    """Build and validate the fitted model using pgmpy's discrete BN classes."""
    DiscreteBayesianNetwork, TabularCPD, _ = _require_pgmpy()
    model = DiscreteBayesianNetwork(graph_edges(fitted.causes))
    parents = fitted.parents
    cpds = []
    for variable in fitted.variables:
        evidence = parents[variable]
        configs = list(itertools.product((False, True), repeat=len(evidence)))
        values = [
            [fitted.cpts[variable][config][state] for config in configs]
            for state in range(2)
        ]
        state_names = {node: [False, True] for node in [variable, *evidence]}
        cpd = TabularCPD(
            variable=variable,
            variable_card=2,
            values=values,
            evidence=evidence or None,
            evidence_card=[2] * len(evidence) if evidence else None,
            state_names=state_names,
        )
        cpds.append(cpd)
    model.add_cpds(*cpds)
    if not model.check_model():
        raise ValueError("pgmpy rejected the fitted Bayesian network or its CPDs.")
    return model


def exact_probability(fitted, variable, evidence=None, event_value=True):
    """Compute P(variable=event_value | evidence) with pgmpy variable elimination."""
    _, _, VariableElimination = _require_pgmpy()
    if variable not in fitted.variables:
        raise ValueError(f"Unknown query variable: {variable}")
    evidence = {} if evidence is None else dict(evidence)
    if variable in evidence:
        raise ValueError("The query variable cannot also be evidence.")
    for node, value in evidence.items():
        if node not in fitted.variables:
            raise ValueError(f"Unknown evidence variable: {node}")
        evidence[node] = _binary(value, node)
    event_value = _binary(event_value, variable)
    inference = VariableElimination(build_pgmpy_model(fitted))
    factor = inference.query(
        variables=[variable],
        evidence=evidence or None,
        show_progress=False,
    )
    states = factor.state_names[variable]
    return float(factor.values[list(states).index(event_value)])


def rejection_sampling(fitted, variable, evidence=None, *, samples=1000, seed=42,
                       event_value=True):
    """Estimate a conditional probability using hand-written rejection sampling."""
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if variable not in fitted.variables:
        raise ValueError(f"Unknown query variable: {variable}")
    evidence = {} if evidence is None else dict(evidence)
    if variable in evidence:
        raise ValueError("The query variable cannot also be evidence.")
    for node, value in evidence.items():
        if node not in fitted.variables:
            raise ValueError(f"Unknown evidence variable: {node}")
        evidence[node] = _binary(value, node)
    event_value = _binary(event_value, variable)

    rng = random.Random(seed)
    parents = fitted.parents
    topological = [WEATHER, RUSH_HOUR, CONGESTION, *fitted.causes, DELIVERY_DELAY]
    accepted = 0
    event_count = 0
    started = perf_counter()
    for _ in range(samples):
        sample = {}
        for node in topological:
            config = tuple(sample[parent] for parent in parents[node])
            p0, p1 = fitted.cpts[node][config]
            sample[node] = rng.random() >= p0
        if any(sample[node] != value for node, value in evidence.items()):
            continue
        accepted += 1
        event_count += int(sample[variable] == event_value)

    estimate = None if accepted == 0 else event_count / accepted
    return {
        "probability": estimate,
        "samples": samples,
        "accepted_samples": accepted,
        "event_count": event_count,
        "runtime_seconds": perf_counter() - started,
    }


def explaining_away_queries(fitted):
    """Compare cause-a probability with and without observing cause-b."""
    cause_a, cause_b = fitted.causes
    # Query variable cannot be part of evidence: move delay to the query and
    # condition on a positive delay by using joint conditional probabilities.
    # P(A | D, W, R, C) = P(A,D | W,R,C) / P(D | W,R,C).
    context = {WEATHER: True, RUSH_HOUR: True, CONGESTION: True}
    numerator = exact_joint_probability(
        fitted, {cause_a: True, DELIVERY_DELAY: True}, context
    )
    denominator = exact_probability(
        fitted, DELIVERY_DELAY, context, event_value=True
    )
    with_a_unknown = numerator / denominator if denominator else None
    numerator_with_b = exact_joint_probability(
        fitted,
        {cause_a: True, DELIVERY_DELAY: True, cause_b: True},
        context,
    )
    denominator_with_b = exact_joint_probability(
        fitted, {DELIVERY_DELAY: True, cause_b: True}, context
    )
    with_b_observed = (
        numerator_with_b / denominator_with_b if denominator_with_b else None
    )
    return {
        "target_cause": cause_a,
        "explaining_cause": cause_b,
        "context": context,
        "probability_target_given_delay": with_a_unknown,
        "probability_target_given_delay_and_other_cause": with_b_observed,
        "interpretation": (
            "Conditioning on the other observed cause explains part of the "
            "delay, reducing the posterior probability of the target cause."
            if with_a_unknown is not None and with_b_observed is not None
            and with_b_observed < with_a_unknown
            else "Compare the two posterior probabilities for this fitted data."
        ),
    }


def exact_joint_probability(fitted, assignments, evidence=None):
    """Return the exact probability of a joint binary assignment given evidence."""
    _, _, VariableElimination = _require_pgmpy()
    assignments = {node: _binary(value, node) for node, value in assignments.items()}
    evidence = {} if evidence is None else {
        node: _binary(value, node) for node, value in evidence.items()
    }
    if set(assignments) & set(evidence):
        raise ValueError("Joint assignments and evidence must use different variables.")
    if any(node not in fitted.variables for node in (*assignments, *evidence)):
        raise ValueError("Unknown variable in joint query.")
    model = build_pgmpy_model(fitted)
    inference = VariableElimination(model)
    if evidence:
        p_evidence = _factor_probability(inference.query(
            variables=list(evidence), show_progress=False
        ), evidence)
        p_joint = _factor_probability(inference.query(
            variables=[*assignments, *evidence], show_progress=False
        ), {**assignments, **evidence})
        return 0.0 if p_evidence == 0 else p_joint / p_evidence
    return _factor_probability(
        inference.query(variables=list(assignments), show_progress=False),
        assignments,
    )


def _factor_probability(factor, assignment):
    index = tuple(
        list(factor.state_names[node]).index(assignment[node])
        for node in factor.variables
    )
    return float(factor.values[index])


def standard_queries(fitted):
    """Run three assignment-aligned risk queries and an explaining-away query."""
    cause_a, cause_b = fitted.causes
    queries = {
        "delay_given_congestion": {
            "variable": DELIVERY_DELAY,
            "evidence": {CONGESTION: True},
        },
        "delay_given_bad_weather_and_rush_hour": {
            "variable": DELIVERY_DELAY,
            "evidence": {WEATHER: True, RUSH_HOUR: True},
        },
        "delay_given_cause_and_congestion": {
            "variable": DELIVERY_DELAY,
            "evidence": {cause_a: True, CONGESTION: True},
        },
        "delay_given_other_cause_and_congestion": {
            "variable": DELIVERY_DELAY,
            "evidence": {cause_b: True, CONGESTION: True},
        },
    }
    results = {}
    for name, query in queries.items():
        results[name] = {
            **query,
            "probability": exact_probability(
                fitted,
                query["variable"],
                query["evidence"],
                event_value=True,
            ),
        }
    return {"queries": results, "explaining_away": explaining_away_queries(fitted)}


def _cause_rate(cause):
    return CAUSE_BASE_RATES.get(cause, 0.03)


def _make_risk_simulation_context():
    """Prepare the unchanged city and a minimal, reproducible simulator setup."""
    instance, grid, terrain_costs = load_instance()
    problem = DeliveryProblem(
        grid=grid,
        terrain_costs=terrain_costs,
        start=tuple(instance["start"]),
        delivery_stops=tuple(tuple(stop) for stop in instance["delivery_stops"]),
    )
    rules = deepcopy(load_rules())
    rules["fog"]["enabled"] = False
    rules["rival"]["enabled"] = False
    rules["fragile"]["enabled"] = False
    rules["tolls"]["enabled"] = False
    rules["simulation"]["slip_aware_tactics"] = False
    baseline = plan_route(problem, algorithm="astar", heuristic="custom")
    if baseline.status != "success":
        raise RuntimeError(f"Baseline route failed: {baseline.status}")
    baseline_steps = len(baseline.actions)
    closure_candidates = sorted({
        state.position for state in baseline.states[1:-1]
        if state.position != problem.start
        and state.position not in problem.delivery_stops
    })
    if not closure_candidates:
        raise RuntimeError("No eligible cell on the baseline route for a closure scenario.")
    return instance, grid, terrain_costs, problem, rules, baseline_steps, closure_candidates


def simulate_risk_observation(seed, causes, context=None):
    """Run one delivery-simulator episode under sampled environment conditions."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    causes = tuple(causes)
    rng = random.Random(seed)
    if context is None:
        context = _make_risk_simulation_context()
    instance, base_grid, terrain_costs, base_problem, base_rules, baseline_steps, closures = context

    weather = rng.random() < WEATHER_RATE
    rush_hour = rng.random() < RUSH_HOUR_RATE
    p_congestion = min(
        0.95,
        CONGESTION_BASE_RATE
        + CONGESTION_WEATHER_EFFECT * int(weather)
        + CONGESTION_RUSH_EFFECT * int(rush_hour),
    )
    congestion = rng.random() < p_congestion
    event_flags = {
        cause: rng.random() < _cause_rate(cause)
        for cause in causes
    }

    rules = deepcopy(base_rules)
    rules["slip"]["probability"] = min(
        0.65,
        rules["slip"]["probability"] + 0.15 * int(weather),
    )
    traffic_wait_probability = min(
        0.80,
        0.02 + 0.12 * int(rush_hour) + 0.35 * int(congestion),
    )
    initial_delay_steps = sum(
        10 if cause in ("vehicle_breakdown", "equipment_failure")
        else 8 if cause == "power_outage"
        else 0
        for cause, occurred in event_flags.items() if occurred
    )

    problem = base_problem
    if event_flags.get("road_closure", False):
        closed_cell = rng.choice(closures)
        closed_grid = np.array(base_grid, copy=True)
        closed_grid[closed_cell] = -1
        problem = DeliveryProblem(
            grid=closed_grid,
            terrain_costs=terrain_costs,
            start=base_problem.start,
            delivery_stops=base_problem.delivery_stops,
        )
    else:
        closed_cell = None

    episode_seed = rng.randrange(0, 2**32)
    episode = simulate_episode(
        problem,
        rules,
        episode_seed,
        algorithm="astar",
        heuristic="custom",
        max_steps=rules["simulation"]["max_steps"],
        keep_trace=False,
        traffic_wait_probability=traffic_wait_probability,
        initial_delay_steps=initial_delay_steps,
    )
    deadline = max(baseline_steps + 10, math.ceil(baseline_steps * 1.35))
    delayed = episode["status"] != "win" or episode["elapsed_steps"] > deadline
    row = {
        WEATHER: weather,
        RUSH_HOUR: rush_hour,
        CONGESTION: congestion,
        **event_flags,
        DELIVERY_DELAY: delayed,
        "simulation_status": episode["status"],
        "simulation_reason": episode["reason"],
        "steps": episode["steps"],
        "elapsed_steps": episode["elapsed_steps"],
        "deadline_steps": deadline,
        "route_cost": episode["movement_cost"],
        "closed_cell": "" if closed_cell is None else f"{closed_cell[0]},{closed_cell[1]}",
        "seed": seed,
        "team_stamp": team_stamp(),
    }
    return row


def generate_simulation_observations(count=2000, seed=None, settings=None,
                                     output_path=OBSERVATIONS_PATH):
    """Run the delivery simulator repeatedly and save raw observations."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer.")
    settings = load_project_settings() if settings is None else settings
    causes = risk_causes(settings)
    if seed is None:
        seed = int(settings["generation_seed"])
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    context = _make_risk_simulation_context()
    rows = [
        simulate_risk_observation(seed + index, causes, context)
        for index in range(count)
    ]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with Path(output_path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def save_fitted_model(fitted, path=MODEL_PATH):
    """Save the learned graph, counts, smoothed CPTs and training provenance."""
    parents = fitted.parents
    payload = {
        "team_stamp": team_stamp(),
        "variables": list(fitted.variables),
        "causes": list(fitted.causes),
        "edges": [list(edge) for edge in graph_edges(fitted.causes)],
        "parents": parents,
        "sample_count": fitted.sample_count,
        "simulation_assumptions": SIMULATION_ASSUMPTIONS,
        "smoothing": "symmetric Laplace add-alpha",
        "alpha": fitted.smoothing_alpha,
        "cpts": {
            variable: {
                "|".join("1" if value else "0" for value in config): {
                    "P(false)": probabilities[0],
                    "P(true)": probabilities[1],
                    "counts": list(fitted.counts[variable][config]),
                }
                for config, probabilities in fitted.cpts[variable].items()
            }
            for variable in fitted.variables
        },
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_fitted_model(path=MODEL_PATH):
    """Load the saved empirical CPTs for UI and LLM risk queries."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    causes = tuple(payload["causes"])
    expected_variables = variables_for(causes)
    if tuple(payload["variables"]) != expected_variables:
        raise ValueError("Saved Bayesian model has an unexpected variable list.")
    cpts = {}
    counts = {}
    for variable in expected_variables:
        cpts[variable] = {}
        counts[variable] = {}
        for encoded_config, values in payload["cpts"][variable].items():
            config = (
                tuple(value == "1" for value in encoded_config.split("|"))
                if encoded_config else ()
            )
            probabilities = (float(values["P(false)"]), float(values["P(true)"]))
            if not all(math.isfinite(value) and 0 <= value <= 1
                       for value in probabilities):
                raise ValueError(f"Saved CPT for {variable} contains invalid probabilities.")
            if not math.isclose(sum(probabilities), 1.0, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Saved CPT for {variable} is not normalized.")
            cpts[variable][config] = probabilities
            counts[variable][config] = tuple(int(count) for count in values["counts"])
    return FittedBayesianNetwork(
        causes=causes,
        cpts=cpts,
        counts=counts,
        sample_count=int(payload["sample_count"]),
        smoothing_alpha=float(payload["alpha"]),
    )


def _evidence_matches(sample, evidence):
    return all(sample[node] == value for node, value in evidence.items())


def evaluate_exact_vs_sampling(fitted, sample_sizes=(1000, 100000), seed=42):
    """Compare exact pgmpy queries with the custom rejection sampler."""
    query_specs = {
        "delay_given_congestion": {CONGESTION: True},
        "delay_given_bad_weather_and_rush_hour": {
            WEATHER: True,
            RUSH_HOUR: True,
        },
        f"delay_given_{fitted.causes[0]}_and_congestion": {
            fitted.causes[0]: True,
            CONGESTION: True,
        },
    }
    results = {}
    for number, (name, evidence) in enumerate(query_specs.items()):
        exact = exact_probability(fitted, DELIVERY_DELAY, evidence, True)
        results[name] = {
            "query": DELIVERY_DELAY,
            "evidence": evidence,
            "exact_probability": exact,
            "sampling": {},
        }
        for sample_count in sample_sizes:
            estimate = rejection_sampling(
                fitted,
                DELIVERY_DELAY,
                evidence,
                samples=sample_count,
                seed=seed + number,
            )
            estimate["absolute_error"] = (
                None if estimate["probability"] is None
                else abs(estimate["probability"] - exact)
            )
            results[name]["sampling"][str(sample_count)] = estimate
    return results


def draw_network(fitted, output_path=GRAPH_PATH):
    """Draw the six-node causal graph with the team stamp."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5.8))
    positions = {
        WEATHER: (0.08, 0.78),
        RUSH_HOUR: (0.08, 0.25),
        CONGESTION: (0.43, 0.78),
        fitted.causes[0]: (0.43, 0.35),
        fitted.causes[1]: (0.43, 0.08),
        DELIVERY_DELAY: (0.84, 0.48),
    }
    labels = {
        WEATHER: "Weather",
        RUSH_HOUR: "Rush hour",
        CONGESTION: "Congestion",
        fitted.causes[0]: fitted.causes[0].replace("_", " ").title(),
        fitted.causes[1]: fitted.causes[1].replace("_", " ").title(),
        DELIVERY_DELAY: "Delivery delay",
    }
    for parent, child in graph_edges(fitted.causes):
        x1, y1 = positions[parent]
        x2, y2 = positions[child]
        axis.annotate(
            "", xy=(x2 - 0.085, y2), xytext=(x1 + 0.085, y1),
            arrowprops={"arrowstyle": "->", "color": "#526174", "lw": 1.5,
                        "shrinkA": 8, "shrinkB": 8,
                        "connectionstyle": "arc3,rad=0.05"},
        )
    for variable, (x, y) in positions.items():
        axis.text(
            x, y, labels[variable], ha="center", va="center", fontsize=10,
            bbox={"boxstyle": "round,pad=0.55", "facecolor": "#e9f0f7",
                  "edgecolor": "#36546f", "linewidth": 1.3},
            zorder=3,
        )
    axis.set_title("Delivery-delay Bayesian network", fontsize=14, pad=16)
    axis.text(0.5, -0.08, team_stamp(), transform=axis.transAxes,
              ha="center", va="top", fontsize=8, color="#374151")
    axis.set_xlim(-0.08, 1.02)
    axis.set_ylim(-0.12, 1.02)
    axis.axis("off")
    figure.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return Path(output_path)


def write_evaluation_report(fitted, sampling_sizes=(1000, 100000), seed=42,
                            output_path=EVALUATION_PATH):
    queries = standard_queries(fitted)
    comparisons = evaluate_exact_vs_sampling(fitted, sampling_sizes, seed)
    report = {
        "team_stamp": team_stamp(),
        "sample_count": fitted.sample_count,
        "causes": list(fitted.causes),
        "simulation_assumptions": SIMULATION_ASSUMPTIONS,
        "exact_queries": queries,
        "exact_vs_rejection_sampling": comparisons,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    settings = load_project_settings()
    seed = int(settings["generation_seed"])
    observations = generate_simulation_observations(
        count=2000,
        seed=seed,
        settings=settings,
    )
    fitted = estimate_cpts(observations, risk_causes(settings), alpha=LAPLACE_ALPHA)
    build_pgmpy_model(fitted)
    save_fitted_model(fitted)
    report = write_evaluation_report(fitted, seed=seed)
    draw_network(fitted)
    print(team_stamp())
    print("Bayesian risk model trained from delivery-simulator observations.")
    print("Observed episodes:", fitted.sample_count)
    print("Risk causes:", ", ".join(fitted.causes))
    print("Raw data:", OBSERVATIONS_PATH)
    print("Learned CPTs:", MODEL_PATH)
    print("Inference comparison:", EVALUATION_PATH)
    print("Network graph:", GRAPH_PATH)
    for name, query in report["exact_queries"]["queries"].items():
        print(f"{name}: {query['probability']:.4f}")


if __name__ == "__main__":
    main()
