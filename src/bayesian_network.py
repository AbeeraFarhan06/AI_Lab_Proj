"""Learn and query a delivery-delay Bayesian network from seeded simulations.

Binary variables: weather, rush hour, congestion, the two extra causes of the
instance (``bn_extra_causes``; ours are public_event and sensor_outage) and
delivery delay. Each extra cause acts either on congestion (a public event or
roadworks fill the streets) or directly on the delivery (a sensor outage,
driver fatigue or a vehicle in poor condition slows the vehicle itself).

Every training row is one run of our delivery simulator (rival off, so the
label measures lateness, not interception). A run is *delayed* when it takes
more simulator steps than the deadline. Scenario rates, cause effects and the
deadline are documented assumptions, not measurements of a real city.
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
    "public_event": 0.15,
    "roadworks": 0.15,
    "sensor_outage": 0.12,
    "driver_fatigue": 0.12,
    "vehicle_condition": 0.12,
}
# Where each extra cause enters the network (all five causes the instructor's
# generator can assign, so a changed instance still works).
CAUSE_ROLE = {
    "public_event": CONGESTION,
    "roadworks": CONGESTION,
    "sensor_outage": DELIVERY_DELAY,
    "driver_fatigue": DELIVERY_DELAY,
    "vehicle_condition": DELIVERY_DELAY,
}
CONGESTION_CAUSE_EFFECT = 0.40
# The deadline: a run is late when it needs more than this many steps more
# than the planned route: 1.5 x the 47-step baseline + 12 = 83 steps, about
# the 90th percentile of clear, off-peak runs (slips alone make runs longer).
DEADLINE_FACTOR = 1.5
DEADLINE_SLACK = 12
LAPLACE_ALPHA = 1.0
SIMULATION_ASSUMPTIONS = {
    "weather_probability": WEATHER_RATE,
    "rush_hour_probability": RUSH_HOUR_RATE,
    "congestion_probability": (
        "min(0.95, 0.08 + 0.20 * weather + 0.40 * rush_hour)"
    ),
    "risk_cause_probabilities": CAUSE_BASE_RATES,
    "cause_roles": CAUSE_ROLE,
    "congestion_cause_effect": "a congestion-role cause adds 0.40 to P(congestion)",
    "weather_effect": "Adds 0.08 to simulator slip probability.",
    "traffic_wait_probability": "min(0.80, 0.02 + 0.20 * congestion + 0.10 * driver_fatigue)",
    "sensor_outage_effect": "fog on (sees 2 cells) and 4 recalibration steps are added",
    "vehicle_condition_effect": "8 extra steps",
    "rival": "disabled in training runs, so delay measures lateness only",
    "delay_label": "Run not finished, or elapsed steps > ceil(1.5 * baseline) + 12 (= 83).",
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
    """Variables in topological order (causes come before congestion)."""
    return (WEATHER, RUSH_HOUR, *causes, CONGESTION, DELIVERY_DELAY)


def cause_role(cause):
    return CAUSE_ROLE.get(cause, DELIVERY_DELAY)


def graph_edges(causes):
    """Return the acyclic causal graph, in stable parent-ordering order.

    weather -> congestion <- rush hour;  congestion -> delay <- weather;
    each extra cause -> congestion or -> delay (``CAUSE_ROLE``).
    """
    if len(causes) != 2 or len(set(causes)) != 2:
        raise ValueError("Exactly two distinct risk causes are required.")
    edges = [(WEATHER, CONGESTION), (RUSH_HOUR, CONGESTION)]
    edges += [(cause, CONGESTION) for cause in causes if cause_role(cause) == CONGESTION]
    edges += [(WEATHER, DELIVERY_DELAY), (CONGESTION, DELIVERY_DELAY)]
    edges += [(cause, DELIVERY_DELAY) for cause in causes if cause_role(cause) == DELIVERY_DELAY]
    return tuple(edges)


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
    topological = list(fitted.variables)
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


def _posterior(fitted, target, evidence):
    """P(target = True | evidence) by exact inference."""
    return exact_probability(fitted, target, evidence, event_value=True)


def explaining_away_queries(fitted):
    """Explaining away between two parents of the same child.

    For each extra cause C with child X (delay or congestion) and another
    parent O of X: compare P(C | X) with P(C | X, O). Observing O explains X,
    so the posterior of C drops although C and O are independent a priori.
    """
    results = []
    for cause in fitted.causes:
        child = cause_role(cause)
        other = CONGESTION if child == DELIVERY_DELAY else RUSH_HOUR
        prior = _posterior(fitted, cause, {})
        given_child = _posterior(fitted, cause, {child: True})
        given_both = _posterior(fitted, cause, {child: True, other: True})
        results.append({
            "target_cause": cause,
            "observed_effect": child,
            "explaining_cause": other,
            "prior": prior,
            "probability_target_given_effect": given_child,
            "probability_target_given_effect_and_other_cause": given_both,
            "explains_away": given_both < given_child,
            "interpretation": (
                f"Seeing {child.replace('_', ' ')} raises P({cause}) from {prior:.3f} to "
                f"{given_child:.3f}; also seeing {other.replace('_', ' ')} explains the "
                f"{child.replace('_', ' ')} and lowers it to {given_both:.3f}."),
        })
    return results


QUERY_SPECS = {
    "delay_given_rain_and_rush_hour": {WEATHER: True, RUSH_HOUR: True},
    "delay_given_clear_off_peak": {WEATHER: False, RUSH_HOUR: False},
    "delay_given_congestion": {CONGESTION: True},
}


def query_specs(fitted):
    specs = dict(QUERY_SPECS)
    for cause in fitted.causes:
        # Congestion left unobserved: the network fills in the missing value.
        specs[f"delay_given_{cause}"] = {cause: True}
    return specs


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
    """Exact delay queries plus the explaining-away queries."""
    results = {}
    for name, evidence in query_specs(fitted).items():
        results[name] = {"variable": DELIVERY_DELAY, "evidence": evidence,
                         "probability": exact_probability(fitted, DELIVERY_DELAY, evidence, True)}
    results["delay_no_evidence"] = {"variable": DELIVERY_DELAY, "evidence": {},
                                    "probability": exact_probability(fitted, DELIVERY_DELAY, {}, True)}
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
    rules["fog"]["radius"] = 2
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
    event_flags = {cause: rng.random() < _cause_rate(cause) for cause in causes}
    congestion_push = sum(CONGESTION_CAUSE_EFFECT for cause, on in event_flags.items()
                          if on and cause_role(cause) == CONGESTION)
    p_congestion = min(
        0.95,
        CONGESTION_BASE_RATE
        + CONGESTION_WEATHER_EFFECT * int(weather)
        + CONGESTION_RUSH_EFFECT * int(rush_hour)
        + congestion_push,
    )
    congestion = rng.random() < p_congestion

    rules = deepcopy(base_rules)
    rules["slip"]["probability"] = min(
        0.65,
        rules["slip"]["probability"] + 0.08 * int(weather),
    )
    traffic_wait_probability = min(
        0.80,
        0.02 + 0.20 * int(congestion) + 0.10 * int(event_flags.get("driver_fatigue", False)),
    )
    initial_delay_steps = 0
    if event_flags.get("sensor_outage", False):
        rules["fog"]["enabled"] = True      # sees only cells within 2 steps
        initial_delay_steps += 4            # recalibration
    if event_flags.get("vehicle_condition", False):
        initial_delay_steps += 8
    problem = base_problem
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
    deadline = math.ceil(baseline_steps * DEADLINE_FACTOR) + DEADLINE_SLACK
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
    specs = query_specs(fitted)
    query_specs_ = {name: specs[name] for name in
                    ("delay_given_rain_and_rush_hour", "delay_given_congestion",
                     f"delay_given_{fitted.causes[1]}")}
    results = {}
    for number, (name, evidence) in enumerate(query_specs_.items()):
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
    to_congestion = [c for c in fitted.causes if cause_role(c) == CONGESTION]
    to_delay = [c for c in fitted.causes if cause_role(c) == DELIVERY_DELAY]
    positions = {WEATHER: (0.10, 0.82), RUSH_HOUR: (0.10, 0.50),
                 CONGESTION: (0.48, 0.50), DELIVERY_DELAY: (0.88, 0.50)}
    for index, cause in enumerate(to_congestion):
        positions[cause] = (0.10, 0.18) if index == 0 else (0.30, 0.95)
    for index, cause in enumerate(to_delay):
        positions[cause] = (0.48, 0.12) if index == 0 else (0.70, 0.90)
    labels = {variable: variable.replace("_", " ").capitalize() for variable in positions}
    for parent, child in graph_edges(fitted.causes):
        bend = -0.30 if (parent, child) == (WEATHER, DELIVERY_DELAY) else 0.0
        axis.annotate(
            "", xy=positions[child], xytext=positions[parent],
            arrowprops={"arrowstyle": "-|>", "color": "#526174", "lw": 1.5,
                        "shrinkA": 30, "shrinkB": 46, "mutation_scale": 14,
                        "connectionstyle": f"arc3,rad={bend}"},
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
