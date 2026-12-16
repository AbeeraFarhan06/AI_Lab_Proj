r"""One command that reproduces every result, figure and report.

    .\.venv\Scripts\python.exe run_all.py            # everything (about 15-20 min)
    .\.venv\Scripts\python.exe run_all.py --reuse-results   # figures and reports only

Keep Ollama running with qwen3:4b so the dispatcher test runs too.
"""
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
from src.project_figures import main as project_figures
from src.word_report import update_report as update_word_report
from src.summary import main as print_summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-results", action="store_true",
                        help="Rebuild the figures and report using existing measurements.")
    args = parser.parse_args(argv)
    started = perf_counter()
    print(team_stamp(), flush=True)
    if not args.reuse_results:
        train_risk_model()
        # Needs Ollama with qwen3:4b; without it the saved evaluation is kept.
        run_evaluation()
        world.main([])
    visualize.main([])
    if not args.reuse_results:
        print("Saved", search_experiments(30), flush=True)
        print("Saved", game_experiments(30), flush=True)
        print("Saved", tactical_validation(30), flush=True)
        print("Saved", slip_control_experiments(30), flush=True)
        print("Saved project comparison", run_project(10), flush=True)
    project_figures()
    print("Saved", build_report(), flush=True)
    print("Saved semester project report", build_project_report(), flush=True)
    # Fills Table 10, the failure analysis and Fig. 9 of the Word report from
    # the Qwen evaluation (skipped if that evaluation has not been run).
    update_word_report()
    print_summary()
    print(f"Completed in {perf_counter() - started:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
