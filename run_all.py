"""Regenerate baseline experiment tables, figures, and the technical report."""
import argparse
from time import perf_counter

from src import visualize, world
from src.branding import team_stamp
from src.experiments import game_experiments, search_experiments, slip_control_experiments, tactical_validation
from src.report import build_report
from src.project_control import run_project
from src.project_report import build_report as build_project_report
from src.bayesian_network import main as train_risk_model
from src.llm.run_evaluation import run_evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-results", action="store_true",
                        help="Rebuild the figures and report using existing measurements.")
    args = parser.parse_args(argv)
    started = perf_counter()
    print(team_stamp(), flush=True)
    if not args.reuse_results:
        train_risk_model()
        run_evaluation()
        world.main([])
    visualize.main([])
    if not args.reuse_results:
        print("Saved", search_experiments(30), flush=True)
        print("Saved", game_experiments(30), flush=True)
        print("Saved", tactical_validation(30), flush=True)
        print("Saved", slip_control_experiments(30), flush=True)
        print("Saved project comparison", run_project(10), flush=True)
    print("Saved", build_report(), flush=True)
    print("Saved semester project report", build_project_report(), flush=True)
    print(f"Completed in {perf_counter() - started:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
