"""Reproducible Parts B and C experiments with retained raw observations."""
import argparse
from collections import Counter, deque
from copy import deepcopy
from dataclasses import replace
from itertools import product
import json
from math import isfinite
import random

from src.artifacts import RESULTS, mean_ci95, wilson95, write_csv, write_json
from src.branding import team_stamp
from src.config import load_rules, make_problem, team_seed
from src.game_search import choose_competitive_action
from src.heuristics import make_heuristic
from src.rival import DEFAULT_WEIGHTS, GameState, ReducedGame
from src.scenarios import connected_cells, full_scenario, reduced_scenario
from src.search import SearchLimits, plan_route
from src.simulator import simulate_episode

BASELINES = ("manhattan", "farthest", "mst", "custom_no_protection", "custom")
SEARCH_CASES = ("bfs", "ucs", "dls", "ids", "greedy", "astar")
MEASURES = ("nodes_expanded", "nodes_generated", "runtime_seconds", "peak_memory_bytes",
            "total_cost", "solution_depth", "toll_used", "path_cycles_skipped")


def search_row(problem, algorithm, heuristic, limits, case, **options):
    result = plan_route(problem, algorithm=algorithm, heuristic=heuristic, limits=limits, **options)
    row = result.to_dict(include_route=False)
    row.pop("states")
    row.pop("actions")
    return {"case": case, **row}


def consistency(problem, trials=2500):
    """Sample valid reachable states by walks restarted from the depot."""
    rng = random.Random(team_seed() ^ 0xC01151)
    estimates = {name: make_heuristic(problem, name) for name in BASELINES}
    results = {name: {"checked": 0, "violations": 0, "max_violation": 0.0,
                      "infinite_cases": 0} for name in estimates}
    state = problem.initial_state()
    for index in range(trials):
        if index % 75 == 0 or problem.is_goal(state):
            state = problem.initial_state()
        transitions = [item for item in problem.successors(state) if not problem.is_failure(item.next_state)]
        if not transitions:
            state = problem.initial_state()
            continue
        for name, estimate in estimates.items():
            old = estimate(state)
            for step in transitions:
                new = estimate(step.next_state)
                row = results[name]
                row["checked"] += 1
                if not (isfinite(old) and isfinite(new)):
                    row["infinite_cases"] += 1
                    violation = float("inf") if not isfinite(old) and isfinite(new) else 0.0
                else:
                    violation = old - step.movement_cost - new
                if violation > 1e-9:
                    row["violations"] += 1
                    row["max_violation"] = (None if not isfinite(violation) or row["max_violation"] is None
                                            else max(violation, row["max_violation"]))
        state = rng.choice(transitions).next_state
    return results


def search_experiments(count):
    base = make_problem()
    limits = SearchLimits(max_expansions=3000, max_seconds=12, max_depth=16)
    full_limits = replace(limits, max_expansions=12000, max_depth=65)
    all_rows, manifests = [], []
    cases = [(name, "custom", "algorithm") for name in SEARCH_CASES if name != "astar"]
    cases += [("astar", name, "heuristic") for name in BASELINES]
    cases += [("weighted_astar", "custom", "weighted")]
    for index in range(count):
        problem, manifest = reduced_scenario(index)
        manifests.append(manifest)
        for algorithm, heuristic, group in cases:
            all_rows.append(search_row(problem, algorithm, heuristic, limits, index,
                                       weight=2.5) | {"group": group})
        memory_limits = replace(limits, memory_limit_bytes=32 * 1024)
        for algorithm in ("ids", "astar"):
            all_rows.append(search_row(problem, algorithm, "custom", memory_limits, index)
                            | {"group": "memory_32_kib"})
    print(f"Search crops complete ({count} paired scenarios). Measuring the full city.", flush=True)
    full_rows = [search_row(base, a, h, full_limits, "ba0a4959", weight=2.5) | {"group": group}
                 for a, h, group in cases]
    write_csv("tables/search_trials.csv", all_rows)
    write_csv("tables/search_full_city.csv", full_rows)
    write_json("logs/search_scenarios.json", {"scenarios": manifests})

    groups = {}
    for row in all_rows:
        key = "/".join((row["group"], row["algorithm"], row["heuristic"]))
        groups.setdefault(key, []).append(row)
    summaries = {}
    for key, rows in groups.items():
        solved = [row for row in rows if row["status"] == "success"]
        summaries[key] = {"outcomes": dict(Counter(row["status"] for row in rows)),
                          "success_rate": wilson95(len(solved), len(rows)),
                          **{m: mean_ci95([row[m] for row in (solved if m in ("total_cost", "solution_depth", "toll_used") else rows)])
                             for m in MEASURES}}
    optimal = {r["case"]: r for r in all_rows if r["group"] == "heuristic" and r["heuristic"] == "custom"}
    ablated = {r["case"]: r for r in all_rows if r["group"] == "heuristic" and r["heuristic"] == "custom_no_protection"}
    weighted_examples = []
    for row in all_rows:
        if row["group"] != "weighted":
            continue
        exact = optimal[row["case"]]
        if (row["status"] == exact["status"] == "success" and row["total_cost"] > exact["total_cost"]
                and row["nodes_expanded"] < exact["nodes_expanded"]):
            gap = 100 * (row["total_cost"] - exact["total_cost"]) / exact["total_cost"]
            weighted_examples.append({"case": row["case"], "gap_pct": gap, "astar": exact, "weighted": row})
    if not weighted_examples:
        for index in range(count, count + 100):
            problem, manifest = reduced_scenario(index)
            exact = search_row(problem, "astar", "custom", limits, index)
            weighted = search_row(problem, "weighted_astar", "custom", limits, index, weight=4)
            if (weighted["status"] == exact["status"] == "success" and weighted["total_cost"] > exact["total_cost"]
                    and weighted["nodes_expanded"] < exact["nodes_expanded"]):
                gap = 100 * (weighted["total_cost"] - exact["total_cost"]) / exact["total_cost"]
                weighted_examples.append({"scenario": manifest, "weight": 4, "gap_pct": gap,
                                          "astar": exact, "weighted": weighted})
                break
    checks = consistency(base)
    first = weighted_examples[0] if weighted_examples else None
    if first:
        first.setdefault("weight", 2.5)
        index = first["astar"]["case"]
        witness, manifest = reduced_scenario(index)
        first["scenario"] = manifest
        first["astar_route"] = plan_route(witness, limits=limits).to_dict()
        first["weighted_route"] = plan_route(witness, algorithm="weighted_astar", limits=limits,
                                             weight=first["weight"]).to_dict()
    return write_json("logs/search_summary.json", {
        "configs": summaries, "full_city": full_rows, "consistency": checks,
        "weighted_suboptimal_faster_examples": weighted_examples,
        "ablation_expansions_saved": mean_ci95([ablated[i]["nodes_expanded"] - optimal[i]["nodes_expanded"]
                                               for i in optimal if optimal[i]["status"] == ablated[i]["status"] == "success"]),
        "limits": vars(limits), "full_city_limits": vars(full_limits),
        "memory_comparison_limit_bytes": 32 * 1024,
    })


# Nodes searched by Minimax and Alpha-Beta at each depth (instance depth is 3).
PRUNING_DEPTHS = (1, 2, 3, 4, 5)


def game_experiments(count):
    base_rules = load_rules()
    tune_rules = deepcopy(base_rules)
    tune_rules["rival"]["spawn_min_distance"] = 3
    tune_rules["simulation"]["max_steps"] = 45
    # Tune the deterministic game weights independently of the slip overlay.
    tune_rules["simulation"]["slip_aware_tactics"] = False
    tuning, tuning_trials = [], []
    tune_cases = [reduced_scenario(200 + index) for index in range(count)]
    profiles = [DEFAULT_WEIGHTS]
    rng = random.Random(team_seed() ^ 0x7A9E)
    for _ in range(7):
        profiles.append({name: value * rng.choice((0.5, 0.8, 1.25, 2.0))
                         for name, value in DEFAULT_WEIGHTS.items()})
    for profile, weights in enumerate(profiles):
        trials = []
        for problem, manifest in tune_cases:
            episode = simulate_episode(problem, tune_rules, manifest["seed"], weights=weights, keep_trace=False)
            trials.append(episode)
            tuning_trials.append({"profile": profile, "status": episode["status"], "reason": episode["reason"],
                                  "deliveries": len(episode["delivered_stops"]), "cost": episode["movement_cost"],
                                  "seed": manifest["seed"], "tactical_nodes": episode["game_nodes"]})
        counts = Counter(episode["status"] for episode in trials)
        tuning.append({"profile": profile, "weights": weights, "wins": counts["win"], "losses": counts["loss"],
                       "draws": counts["draw"], "n": len(trials),
                       "mean_deliveries": sum(len(r["delivered_stops"]) for r in trials) / len(trials),
                       "mean_movement_cost": sum(r["movement_cost"] for r in trials) / len(trials),
                       "win_rate_wilson95": wilson95(counts["win"], len(trials)),
                       "deliveries_ci95": mean_ci95([len(r["delivered_stops"]) for r in trials]),
                       "movement_cost_ci95": mean_ci95([r["movement_cost"] for r in trials])})
    winner = max(tuning, key=lambda row: (row["wins"], -row["losses"], row["mean_deliveries"],
                                         -row["mean_movement_cost"], -row["profile"]))
    print(f"Game weights tuned on {count} scenarios per profile. Evaluating held-out games.", flush=True)

    pruning_rows = []
    for index in range(count):
        problem, manifest = reduced_scenario(400 + index)
        rng = random.Random(manifest["seed"])
        radius = base_rules["rival"]["local_radius"]
        candidates = [p for p in connected_cells(problem.grid, problem.start) if p != problem.start
                      and max(abs(p[axis] - problem.start[axis]) for axis in (0, 1)) <= radius]
        period = base_rules["rival"].get("move_period", 1)
        root = GameState(problem.initial_state(), rng.choice(candidates), round_index=index % period)
        game = ReducedGame(problem, problem.start, problem.delivery_stops[0], radius=radius,
                           weights=winner["weights"], move_period=period)
        for depth in PRUNING_DEPTHS:
            plain = choose_competitive_action(game, root, "minimax", depth, ordered=False)
            for ordered in (False, True):
                pruned = choose_competitive_action(game, root, "alphabeta", depth, ordered=ordered)
                if plain.value != pruned.value:
                    raise AssertionError("Minimax and Alpha-Beta values differ.")
                pruning_rows.append({"seed": manifest["seed"], "depth": depth, "ordered": ordered,
                                     "rival_can_move": (root.round_index + 1) % period == 0,
                                     "minimax_nodes": plain.nodes_visited, "alphabeta_nodes": pruned.nodes_visited,
                                     "pruning_pct": 100 * (plain.nodes_visited - pruned.nodes_visited) / plain.nodes_visited,
                                     "value": plain.value, "minimax_seconds": plain.runtime_seconds,
                                     "alphabeta_seconds": pruned.runtime_seconds})

    games, pairs, traces, manifests, policy_pairs = [], [], [], [], []
    for index in range(count):
        problem, manifest = full_scenario(index)
        manifests.append(manifest)
        episodes = {}
        for probability in (0.0, base_rules["slip"]["probability"], 0.5):
            if probability in episodes:
                continue
            rules = deepcopy(base_rules)
            rules["slip"]["probability"] = probability
            episode = simulate_episode(problem, rules, manifest["seed"], weights=winner["weights"],
                                       keep_trace=index < 2)
            trace = episode.pop("trace")
            if trace:
                traces.append({"seed": manifest["seed"], "slip_probability": probability, "trace": trace})
            row = {"index": index, "slip_probability": probability, **episode}
            episodes[probability] = row
            games.append(row)
        deterministic = episodes[0.0]
        stochastic = episodes[base_rules["slip"]["probability"]]
        if base_rules["simulation"].get("slip_aware_tactics", False):
            baseline_rules = deepcopy(base_rules)
            baseline_rules["simulation"]["slip_aware_tactics"] = False
            baseline = simulate_episode(problem, baseline_rules, manifest["seed"],
                                        weights=winner["weights"], keep_trace=False)
            policy_pairs.append(policy_pair(manifest, baseline, stochastic))
        pairs.append({"index": index, "seed": manifest["seed"], "zero_status": deterministic["status"],
                      "slip_status": stochastic["status"], "zero_cost": deterministic["movement_cost"],
                      "slip_cost": stochastic["movement_cost"],
                      "both_delivered": deterministic["status"] == stochastic["status"] == "win",
                      "cost_difference": stochastic["movement_cost"] - deterministic["movement_cost"]})
        if (index + 1) % 5 == 0:
            print(f"Held-out interceptor games {index + 1}/{count} per probability", flush=True)
    outcomes = {}
    for probability in sorted({row["slip_probability"] for row in games}):
        group = [row for row in games if row["slip_probability"] == probability]
        outcomes[str(probability)] = {
            "outcomes": {status: wilson95(sum(row["status"] == status for row in group), len(group))
                         for status in ("win", "draw", "loss")},
            "reasons": dict(Counter(row["reason"] for row in group)),
            **{metric: mean_ci95([row[metric] for row in group]) for metric in (
                "movement_cost", "steps", "slips", "replans_caused_by_slip", "replans_caused_by_discovery",
                "replans_caused_by_tactics", "blocked_moves", "toll_used", "game_nodes",
                "precautionary_careful_moves", "slip_tactical_overrides")},
        }
        assert all(row["slips"] == row["replans_caused_by_slip"] for row in group)

    write_csv("tables/evaluation_weights.csv", tuning)
    write_csv("tables/evaluation_trials.csv", tuning_trials)
    write_csv("tables/pruning_trials.csv", pruning_rows)
    write_csv("tables/interceptor_trials.csv", games)
    write_csv("tables/slip_pairs.csv", pairs)
    if policy_pairs:
        write_csv("tables/tactical_policy_pairs.csv", policy_pairs)
    write_json("logs/interceptor_traces.json", {"traces": traces, "scenarios": manifests})
    return write_json("logs/game_summary.json", {
        "selected_weights": winner, "rules": base_rules, "tuning_rules": tune_rules, "outcomes": outcomes,
        "paired_cost_difference_all": mean_ci95([row["cost_difference"] for row in pairs]),
        "paired_extra_cost_both_win": mean_ci95([row["cost_difference"] for row in pairs if row["both_delivered"]]),
        "tactical_policy_comparison": summarize_policies(policy_pairs) if policy_pairs else None,
        "pruning": {f"depth_{depth}/ordered_{ordered}": {
            key: mean_ci95([row[key] for row in pruning_rows if row["depth"] == depth and row["ordered"] == ordered])
            for key in ("minimax_nodes", "alphabeta_nodes", "pruning_pct")}
            for depth, ordered in product(PRUNING_DEPTHS, (False, True))},
    })


def policy_pair(manifest, before, after):
    if before["initial_rival_position"] != after["initial_rival_position"]:
        raise AssertionError("Both policies must start against the same interceptor.")
    assert before["slips"] == before["replans_caused_by_slip"]
    assert after["slips"] == after["replans_caused_by_slip"]
    row = {"index": manifest["index"], "seed": manifest["seed"],
           "rival_spawn": before["initial_rival_position"], "start": manifest["start"]}
    for label, result in (("deterministic_tactics", before), ("slip_aware_tactics", after)):
        for key in ("status", "reason", "steps", "movement_cost", "slips", "replans_caused_by_slip",
                    "slip_tactical_overrides"):
            row[f"{label}_{key}"] = result[key]
        row[f"{label}_delivered"] = len(result["delivered_stops"])
    return row


def summarize_policies(pairs):
    total = len(pairs)
    changes = [int(p["slip_aware_tactics_status"] == "win") - int(p["deterministic_tactics_status"] == "win")
               for p in pairs]
    return {
        "count": total,
        "outcomes": {label: {status: wilson95(sum(row[f"{label}_status"] == status for row in pairs), total)
                             for status in ("win", "draw", "loss")}
                     for label in ("deterministic_tactics", "slip_aware_tactics")},
        "gained_wins": changes.count(1),
        "lost_wins": changes.count(-1),
        "paired_win_rate_difference": mean_ci95(changes),
    }


def tactical_validation(count):
    """Repeat the policy comparison on a new seed range with fixed settings."""
    summary = json.loads((RESULTS / "logs/game_summary.json").read_text(encoding="utf-8"))
    weights = summary["selected_weights"]["weights"]
    rules = load_rules()
    updated = deepcopy(rules)
    rules["simulation"]["slip_aware_tactics"] = False
    if not updated["simulation"].get("slip_aware_tactics"):
        raise ValueError("Enable slip-aware tactics before running the policy validation.")
    pairs = []
    for index in range(1000, 1000 + count):
        problem, manifest = full_scenario(index)
        before = simulate_episode(problem, rules, manifest["seed"], weights=weights, keep_trace=False)
        after = simulate_episode(problem, updated, manifest["seed"], weights=weights, keep_trace=False)
        pairs.append(policy_pair(manifest, before, after))
        if len(pairs) % 5 == 0:
            print(f"Fresh policy comparisons {len(pairs)}/{count}", flush=True)
    write_csv("tables/tactical_policy_validation.csv", pairs)
    return write_json("logs/tactical_policy_validation.json", {
        "scenario_start_index": 1000, "rules": updated, "weights": weights,
        **summarize_policies(pairs),
    })


def slip_control_experiments(count):
    """Isolate movement uncertainty in paired games without an interceptor."""
    rules = load_rules()
    rules["rival"]["enabled"] = False
    rules["simulation"]["max_steps"] = 60
    rows, pairs = [], []
    for index in range(count):
        problem, manifest = reduced_scenario(600 + index)
        pair = {}
        for label, probability in (("deterministic", 0.0), ("stochastic", 0.22)):
            rules["slip"]["probability"] = probability
            result = simulate_episode(problem, rules, manifest["seed"], keep_trace=False)
            assert result["slips"] == result["replans_caused_by_slip"]
            pair[label] = result
            rows.append({"scenario_index": index, "condition": label, "slip_probability": probability,
                         **{k: v for k, v in result.items() if k != "trace"}})
        deterministic, stochastic = pair["deterministic"], pair["stochastic"]
        pairs.append({"seed": manifest["seed"], "deterministic": deterministic["status"],
                      "stochastic": stochastic["status"], "stochastic_slips": stochastic["slips"],
                      "cost_delta": stochastic["movement_cost"] - deterministic["movement_cost"]})
    write_csv("tables/slip_control_trials.csv", rows)
    write_csv("tables/slip_control_pairs.csv", pairs)
    return write_json("logs/slip_control_summary.json", {
        "scenario_count": count, "rules_except_probability": rules,
        "outcomes": {mode: dict(Counter(row["status"] for row in rows if row["condition"] == mode))
                     for mode in ("deterministic", "stochastic")},
        "cost_difference_both_win": mean_ci95([p["cost_delta"] for p in pairs
                                               if p["deterministic"] == p["stochastic"] == "win"]),
        "slips": mean_ci95([p["stochastic_slips"] for p in pairs]),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("search", "rival", "tactical", "slip", "all"), default="all")
    parser.add_argument("--scenarios", type=int, default=30)
    args = parser.parse_args(argv)
    if args.scenarios < 1:
        parser.error("--scenarios must be positive")
    print(team_stamp(), flush=True)
    if args.section in ("search", "all"):
        print("Saved", search_experiments(args.scenarios), flush=True)
    if args.section in ("rival", "all"):
        print("Saved", game_experiments(args.scenarios), flush=True)
    if args.section in ("tactical", "all"):
        print("Saved", tactical_validation(args.scenarios), flush=True)
    if args.section in ("slip", "all"):
        print("Saved", slip_control_experiments(args.scenarios), flush=True)


if __name__ == "__main__":
    main()
