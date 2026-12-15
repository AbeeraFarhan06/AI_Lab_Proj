"""Run a live, configurable backend demonstration without editing the base city."""
import argparse
import json
from dataclasses import replace
from math import isfinite

from src.artifacts import RESULTS, write_json
from src.branding import team_stamp
from src.config import load_rules, make_problem, team_seed
from src.observation import observe, planning_problem
from src.search import ALGORITHMS, SearchLimits, plan_route
from src.simulator import simulate_episode
from src.slip_tactics import POLICIES


def prepare_demo_plan(stop_change=None, *, fog=None, tolls=None, fragile=None, fragile_stop_id=None,
                      planning_max_expansions=None, planning_max_seconds=None, first_stop=None):
    """Build the initial planner's view and budget from the live demo settings."""
    rules = load_rules()
    simulation = rules["simulation"]
    if planning_max_expansions is not None:
        simulation["planning_max_expansions"] = planning_max_expansions
    if planning_max_seconds is not None:
        simulation["planning_max_seconds"] = planning_max_seconds
    limits = SearchLimits(simulation["planning_max_expansions"],
                          simulation["planning_max_seconds"], None, 80)
    for key, enabled in (("fog", fog), ("tolls", tolls), ("fragile", fragile)):
        if enabled is not None:
            rules[key]["enabled"] = enabled
    if fragile_stop_id is not None:
        rules["fragile"]["stop_id"] = fragile_stop_id
    problem = make_problem(rules=rules)
    if first_stop is not None:
        problem = replace(problem, first_stop=first_stop)
    if stop_change is not None:
        stop_id, row, col = stop_change
        if stop_id not in range(1, len(problem.delivery_stops) + 1):
            raise ValueError(f"Stop ID must be in 1-{len(problem.delivery_stops)}.")
        stops = list(problem.delivery_stops)
        stops[stop_id - 1] = (row, col)
        problem = replace(problem, delivery_stops=tuple(stops))
    sight = rules["fog"]
    radius = sight["radius"] if sight["enabled"] else sum(problem.grid.shape)
    view = observe(problem.grid, problem.start, radius=radius, geometry=sight["geometry"])
    belief = planning_problem(view, problem.terrain_costs, problem.start, problem.delivery_stops,
                              problem.toll_rules, problem.fragile_rules, problem.first_stop,
                              problem.avoid_terrain)
    return problem, rules, belief, limits


def run_demo(algorithm="astar", slip=None, stop_change=None, *, fog=None, tolls=None,
             fragile=None, fragile_stop_id=None, rival=None, rival_period=None, seed=None,
             max_steps=None, weights=None, slip_aware_tactics=None, tactical_horizon=None,
             threat_detours=None, heuristic="custom",
             planning_max_expansions=None, planning_max_seconds=None, first_stop=None):
    problem, rules, belief, limits = prepare_demo_plan(
        stop_change, fog=fog, tolls=tolls, fragile=fragile, fragile_stop_id=fragile_stop_id,
        planning_max_expansions=planning_max_expansions, planning_max_seconds=planning_max_seconds,
        first_stop=first_stop,
    )
    simulation = rules["simulation"]
    if slip_aware_tactics is not None:
        simulation["slip_aware_tactics"] = slip_aware_tactics
    if threat_detours is not None:
        simulation["threat_detours"] = threat_detours
    if tactical_horizon is not None:
        if tactical_horizon not in (1, 2):
            raise ValueError("Tactical horizon must be one or two turns.")
        simulation["tactical_horizon"] = tactical_horizon
    if simulation.get("threat_detours", False) and algorithm != "astar":
        raise ValueError("Route detours require A*. Select a forecast-only policy for other planners.")
    if rival is not None:
        rules["rival"]["enabled"] = rival
    if slip is not None:
        if not isfinite(slip) or not 0 <= slip <= 1:
            raise ValueError("Slip probability must be between 0 and 1.")
        rules["slip"]["probability"] = slip
    if rival_period is not None:
        if type(rival_period) is not int or rival_period < 1:
            raise ValueError("Interceptor move period must be a positive integer.")
        rules["rival"]["move_period"] = rival_period
    if weights is None:
        summary = RESULTS / "logs" / "game_summary.json"
        if summary.is_file():
            weights = json.loads(summary.read_text(encoding="utf-8"))["selected_weights"]["weights"]
    plan = plan_route(belief, algorithm=algorithm, heuristic=heuristic, limits=limits, measure_memory=False)
    seed = team_seed() if seed is None else seed
    episode = simulate_episode(problem, rules, seed, algorithm=algorithm, heuristic=heuristic,
                               max_steps=max_steps, weights=weights)
    return problem, rules, plan, episode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="astar")
    parser.add_argument("--slip", type=float)
    parser.add_argument("--stop", type=int, nargs=3, metavar=("ID", "ROW", "COL"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--planning-max-expansions", type=int, help="Maximum states expanded per planning attempt.")
    parser.add_argument("--planning-max-seconds", type=float, help="Time budget in seconds per planning attempt.")
    parser.add_argument("--fragile-stop-id", type=int, help="Delivery stop whose parcel is fragile.")
    parser.add_argument("--rival-period", type=int, help="Number of robot rounds per interceptor move.")
    parser.add_argument("--slip-aware-tactics", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tactical-horizon", type=int, choices=(1, 2))
    parser.add_argument("--threat-detours", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rival-policy", choices=POLICIES, help="Select one of the benchmarked tactical policies.")
    for name in ("fog", "tolls", "fragile", "rival"):
        parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    if args.rival_policy:
        if args.tactical_horizon is not None or args.threat_detours is not None:
            parser.error("Choose a rival policy or individual tactical options.")
        args.tactical_horizon, args.threat_detours = POLICIES[args.rival_policy]
    print(team_stamp(), flush=True)
    try:
        problem, rules, plan, episode = run_demo(args.algorithm, args.slip, args.stop, fog=args.fog,
                                                  tolls=args.tolls, fragile=args.fragile,
                                                  fragile_stop_id=args.fragile_stop_id, rival=args.rival,
                                                  rival_period=args.rival_period, seed=args.seed, max_steps=args.steps,
                                                  slip_aware_tactics=args.slip_aware_tactics,
                                                  tactical_horizon=args.tactical_horizon,
                                                  threat_detours=args.threat_detours,
                                                  planning_max_expansions=args.planning_max_expansions,
                                                  planning_max_seconds=args.planning_max_seconds)
    except ValueError as error:
        parser.error(str(error))
    print(f"Initial plan {plan.status}, cost {plan.total_cost}, {plan.nodes_expanded} expansions")
    print(f"Episode {episode['status']} ({episode['reason']}), delivered {episode['delivered_stops']}, "
          f"slips {episode['slips']}, slip replans {episode['replans_caused_by_slip']}, "
          f"travel cost {episode['movement_cost']:g}")
    print("Saved", write_json("logs/live_demo.json", {"rules": rules, "stops": problem.delivery_stops,
                                                     "plan": plan.to_dict(), "episode": episode}))


if __name__ == "__main__":
    main()
