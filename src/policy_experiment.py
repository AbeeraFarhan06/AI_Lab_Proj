"""Compare route and tactics policies on paired full-city scenarios."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from functools import partial
import json

from src.artifacts import RESULTS, mean_ci95, wilson95, write_csv, write_json
from src.branding import team_stamp
from src.config import load_rules
from src.scenarios import full_scenario
from src.simulator import simulate_episode
from src.slip_tactics import POLICIES


def scenario_trials(index, rules, weights, policies):
    problem, manifest = full_scenario(index)
    settings = deepcopy(rules)
    first_spawn = None
    rows = []
    for name in policies:
        horizon, detours = POLICIES[name]
        settings["simulation"].update(tactical_horizon=horizon, threat_detours=detours)
        result = simulate_episode(problem, settings, manifest["seed"], weights=weights, keep_trace=False)
        if first_spawn is None:
            first_spawn = result["initial_rival_position"]
        assert result["initial_rival_position"] == first_spawn
        assert result["slips"] == result["replans_caused_by_slip"]
        rows.append({"index": index, "policy": name, "start": manifest["start"], **{
            key: value for key, value in result.items() if key not in ("trace", "planning_statuses")
        }})
    return rows


def run(start, count, policies, workers=1, tag=None):
    rules = load_rules()
    rules["slip"]["probability"] = 0.22
    rules["simulation"].pop("tactical_horizon", None)
    rules["simulation"].pop("threat_detours", None)
    rules["simulation"]["slip_aware_tactics"] = True
    data = json.loads((RESULTS / "logs/game_summary.json").read_text(encoding="utf-8"))
    weights = data["selected_weights"]["weights"]
    trial = partial(scenario_trials, rules=rules, weights=weights, policies=policies)
    indices = range(start, start + count)
    rows = []

    def record(batches):
        for index, batch in enumerate(batches, 1):
            rows.extend(batch)
            if index % 5 == 0:
                print(f"Compared {index}/{count} scenarios", flush=True)

    if workers == 1:
        record(map(trial, indices))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            record(pool.map(trial, indices))
    outcomes = {}
    baseline = {row["index"]: row["status"] == "win" for row in rows if row["policy"] == policies[0]}
    for policy in policies:
        trials = [row for row in rows if row["policy"] == policy]
        counts = Counter(row["status"] for row in trials)
        delta = [int(row["status"] == "win") - int(baseline[row["index"]]) for row in trials]
        outcomes[policy] = {
            "rates": {status: wilson95(counts[status], count) for status in ("win", "draw", "loss")},
            "paired_win_change": mean_ci95(delta),
            "mean_deliveries": mean_ci95([len(row["delivered_stops"]) for row in trials]),
            "mean_detours": mean_ci95([row["threat_detours"] for row in trials]),
            "mean_winning_cost": mean_ci95([row["movement_cost"] for row in trials if row["status"] == "win"]),
        }
        print(policy, {status: counts[status] for status in ("win", "draw", "loss")}, flush=True)
    name = f"policy_comparison_{start}_{count}" + (f"_{tag}" if tag else "")
    write_csv(f"tables/{name}.csv", rows)
    return write_json(f"logs/{name}.json", {
        "scenario_start": start, "scenarios_per_policy": count, "base_instance": "ba0a4959",
        "rules": rules, "weights": weights, "policies": {name: POLICIES[name] for name in policies},
        "comparison_baseline": policies[0], "outcomes": outcomes,
    })


def combine_fresh_batches():
    """Summarize the same 60 seeds for every tested policy."""
    sources = ("policy_comparison_3000_30", "policy_comparison_3000_30_supplementary",
               "policy_comparison_4000_30", "policy_comparison_4000_30_supplementary")
    rows = {}
    shared = None
    for name in sources:
        summary = json.loads((RESULTS / "logs" / f"{name}.json").read_text(encoding="utf-8"))
        configuration = (summary["base_instance"], summary["rules"], summary["weights"])
        if shared is not None and configuration != shared:
            raise ValueError("Saved batches use different instances, rules, or evaluation weights.")
        shared = configuration
        with (RESULTS / "tables" / f"{name}.csv").open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                key = (int(row["seed"]), row["policy"])
                if key in rows:
                    raise ValueError(f"Duplicate policy trial: {key}")
                rows[key] = row
    seeds = sorted({seed for seed, _ in rows})
    if len(seeds) != 60 or len(rows) != len(seeds) * len(POLICIES):
        raise ValueError("Expected 60 scenarios with exactly one trial for every policy.")
    for seed in seeds:
        starts = {(rows[seed, policy]["start"], rows[seed, policy]["initial_rival_position"])
                  for policy in POLICIES}
        if len(starts) != 1:
            raise ValueError(f"Saved trials disagree on the original positions for seed {seed}.")
    outcomes = {}
    for policy in POLICIES:
        counts = Counter(rows[seed, policy]["status"] for seed in seeds)
        changes = [int(rows[seed, policy]["status"] == "win")
                   - int(rows[seed, "one_turn"]["status"] == "win") for seed in seeds]
        outcomes[policy] = {
            "rates": {status: wilson95(counts[status], len(seeds)) for status in ("win", "draw", "loss")},
            "paired_win_change": mean_ci95(changes),
        }
    best = max(POLICIES, key=lambda name: (outcomes[name]["rates"]["win"]["count"],
                                          -outcomes[name]["rates"]["loss"]["count"]))
    base_instance, rules, weights = shared
    return write_json("logs/policy_overview.json", {
        "scenarios_per_policy": len(seeds), "base_instance": base_instance, "rules": rules,
        "weights": weights, "sources": sources, "outcomes": outcomes,
        "best_tested_policy": best, "selection": "most wins; fewer losses break ties",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=3000)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tag", help="Optional label for a supplementary comparison.")
    parser.add_argument("--combine", action="store_true", help="Summarize the two completed fresh batches.")
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or args.workers < 1 or len(set(args.policies)) != len(args.policies):
        parser.error("Use a nonnegative start, positive counts and unique policy names.")
    if args.tag and not args.tag.replace("_", "").isalnum():
        parser.error("Use only letters, numbers and underscores in the tag.")
    print(team_stamp(), flush=True)
    output = combine_fresh_batches() if args.combine else run(args.start, args.count, args.policies, args.workers, args.tag)
    print("Saved", output, flush=True)


if __name__ == "__main__":
    main()
