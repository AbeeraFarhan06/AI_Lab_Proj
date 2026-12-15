"""Compare one-turn and two-turn tactics on paired 22% slip scenarios."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import json

from src.artifacts import RESULTS, mean_ci95, wilson95, write_csv, write_json
from src.branding import team_stamp
from src.config import load_rules
from src.scenarios import full_scenario
from src.simulator import simulate_episode


def paired_trial(index, rules, weights):
    problem, manifest = full_scenario(index)
    row = {"index": index, "seed": manifest["seed"]}
    spawns = []
    for horizon in (1, 2):
        settings = deepcopy(rules)
        settings["simulation"]["tactical_horizon"] = horizon
        result = simulate_episode(problem, settings, manifest["seed"], weights=weights, keep_trace=False)
        if result["slips"] != result["replans_caused_by_slip"]:
            raise AssertionError("Each slip must trigger a replan.")
        spawns.append(result["initial_rival_position"])
        for key in ("status", "reason", "steps", "slips", "movement_cost"):
            row[f"h{horizon}_{key}"] = result[key]
        row[f"h{horizon}_delivered"] = len(result["delivered_stops"])
    if spawns[0] != spawns[1]:
        raise AssertionError("Paired policies must face the same initial rival position.")
    row["rival_spawn"] = spawns[0]
    return row


def run(count, start, workers):
    rules = load_rules()
    rules["simulation"]["slip_aware_tactics"] = True
    rules["simulation"].pop("tactical_horizon", None)
    rules["slip"]["probability"] = 0.22
    summary = json.loads((RESULTS / "logs/game_summary.json").read_text(encoding="utf-8"))
    weights = summary["selected_weights"]["weights"]
    trial = partial(paired_trial, rules=rules, weights=weights)
    rows = []
    indices = range(start, start + count)

    def record(trials):
        for row in trials:
            rows.append(row)
            if len(rows) % 5 == 0:
                print(f"Compared {len(rows)}/{count} paired scenarios", flush=True)

    if workers == 1:
        record(map(trial, indices))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            record(pool.map(trial, indices))
    outcomes = {}
    for horizon in (1, 2):
        counts = Counter(row[f"h{horizon}_status"] for row in rows)
        outcomes[str(horizon)] = {status: wilson95(counts[status], count) for status in ("win", "draw", "loss")}
    win_changes = [int(row["h2_status"] == "win") - int(row["h1_status"] == "win") for row in rows]
    key = f"tactical_horizon_{start}_{count}"
    write_csv(f"tables/{key}.csv", rows)
    return write_json(f"logs/{key}.json", {
        "scenario_start_index": start, "scenarios": count, "shared_rules": rules, "weights": weights,
        "outcomes": outcomes, "paired_win_rate_difference": mean_ci95(win_changes),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=int, default=30)
    parser.add_argument("--start", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.scenarios < 1 or args.start < 0 or args.workers < 1:
        parser.error("Use a nonnegative start with positive scenario and worker counts.")
    print(team_stamp(), flush=True)
    print("Saved", run(args.scenarios, args.start, args.workers), flush=True)


if __name__ == "__main__":
    main()
