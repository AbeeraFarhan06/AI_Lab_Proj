"""Print the main result tables of all four tasks (end of run_all.py).

    python -m src.summary
"""
import json

from src.branding import team_stamp
from src.world import ROOT

RESULTS = ROOT / "results"


def _read(relative):
    path = RESULTS / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _ci(record, scale=1, digits=1):
    mean = record.get("rate", record.get("mean")) * scale
    return f"{mean:.{digits}f} [{record['low'] * scale:.{digits}f}, {record['high'] * scale:.{digits}f}]"


def _table(title, headers, rows):
    widths = [max(len(str(x)) for x in column) for column in zip(headers, *rows)]
    line = "  ".join("-" * w for w in widths)
    print(f"\n{title}\n{line}")
    print("  ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    print(line)
    for row in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(row, widths)))


def main():
    print("\n" + "=" * 78)
    print("RESULTS SUMMARY  |  " + team_stamp())
    print("=" * 78)

    game = _read("logs/game_summary.json")
    if game:
        rows = []
        for depth in (1, 2, 3, 4, 5):
            key = f"depth_{depth}/ordered_True"
            if key in game["pruning"]:
                s = game["pruning"][key]
                rows.append((depth, f"{s['minimax_nodes']['mean']:.1f}", f"{s['alphabeta_nodes']['mean']:.1f}",
                             _ci(s["pruning_pct"])))
        _table("TASK 1  Minimax vs Alpha-Beta (evaluation ordering, 30 roots)",
               ("Depth", "Minimax nodes", "Alpha-Beta nodes", "Saved % [95% CI]"), rows)
        rows = []
        for prob, outcome in game["outcomes"].items():
            o = outcome["outcomes"]
            rows.append((prob, *(f"{o[k]['count']}/{o[k]['n']} [{o[k]['low']:.2f}, {o[k]['high']:.2f}]"
                                 for k in ("win", "draw", "loss")),
                         f"{outcome['replans_caused_by_slip']['mean']:.1f}"))
        _table("TASK 1  30 games per slip probability (Wilson 95% CI)",
               ("Slip", "Win", "Draw", "Loss", "Replans/game"), rows)

    project = _read("experiments/project_comparison.json")
    if project:
        rows = [(r["instance"], r["method"], f"{r['success_runs']}/{r['runs']}",
                 f"{r['assignments_tried']:.0f}", f"{r['runtime_seconds'] * 1000:.1f}")
                for r in project["scheduling_trials"]]
        _table("TASK 2  Fleet scheduling (min-conflicts: mean of 10 seeds)",
               ("Instance", "Method", "Solved", "Assignments", "Time ms"), rows)

    risk = _read("experiments/bayesian_inference.json")
    if risk:
        rows = [(name.replace("_", " "), f"{item['probability']:.3f}")
                for name, item in risk["exact_queries"]["queries"].items()]
        _table("TASK 3  Exact queries (pgmpy)", ("Query", "P"), rows)
        rows = []
        for name, item in risk["exact_vs_rejection_sampling"].items():
            for n, est in item["sampling"].items():
                rows.append((name.replace("_", " "), f"{item['exact_probability']:.4f}", n,
                             est["accepted_samples"], f"{est['probability']:.4f}"))
        _table("TASK 3  Exact vs rejection sampling", ("Query", "Exact", "Samples", "Accepted", "Estimate"), rows)
        for item in risk["exact_queries"]["explaining_away"]:
            print("  Explaining away: " + item["interpretation"])
    if project:
        route = project["risk_route_comparison"]
        print(f"  Risk-aware route changed: {route['route_changed']} "
              f"(real cost {route['baseline_cost']} -> {route['risk_route_real_cost']})")
        rows = [(name, _ci(s["parcel_on_time_rate"], 100) + " %", _ci(s["total_route_cost"], digits=0),
                 _ci(s["rival_interceptions"], digits=2), f"{s['constraint_violations']['mean']:.1f}")
                for name, s in project["configurations"].items()]
        _table(f"TASK 4  C0/C1/C2 over {project['days']} seeded days (mean [95% CI])",
               ("Config", "On-time parcels", "Route cost/day", "Interceptions/day", "Rules broken"), rows)

    llm = _read("experiments/llm_project_evaluation.json")
    if llm and llm.get("evaluation") == "10 plain-language control-tower requests":
        def invented(case):
            names = sorted({key.split(".")[0] for key in case["invented_values"]})
            return (", ".join(names) or "-")[:28]
        rows = [(c["id"], c["prompt"][:38], c["llm_tool"], "yes" if c["wrong_tool"] else "no",
                 invented(c), "rejected" if c["rejected_by_validation"] else
                 ("ok" if c["correct_after_safeguards"] else "error")) for c in llm["cases"]]
        _table(f"TASK 4  Dispatcher test ({llm['model']}): "
               f"{llm['summary']['correct_after_safeguards']}/{llm['summary']['cases']} correct after safeguards",
               ("#", "Request", "LLM chose", "Wrong", "Invented (removed)", "Result"), rows)
    else:
        print("\nTASK 4  Dispatcher test: not run yet (start Ollama with qwen3:4b and rerun).")
    print("\nAll tables: results/tables  |  figures: results/figures  |  reports: output/pdf and the Word report")


if __name__ == "__main__":
    main()
