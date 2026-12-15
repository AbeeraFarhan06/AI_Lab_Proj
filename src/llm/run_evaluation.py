"""Evaluate project-tool selection, arguments, execution, and result handling."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from src.llm.dispatcher import dispatch_request
from src.llm.evaluation_cases import EVALUATION_CASES
from src.world import ROOT

RESULTS_FILE = ROOT / "results" / "experiments" / "llm_project_evaluation.json"
EVALUATION_VERSION = 8


def _tool_success(entry):
    result = entry.get("result", {})
    name = entry.get("tool")
    if name == "simulate":
        return result.get("tool_execution_success") is True
    if name == "plan_route":
        return bool(result.get("result", {}).get("status"))
    if name == "reschedule":
        return "success" in result and "error" not in result
    return result.get("success") is True


def _result_consistent(entry):
    result = entry.get("result", {})
    name = entry.get("tool")
    if name == "plan_route":
        route = result.get("result", {})
        return result.get("success") is (route.get("status") == "success")
    if name == "simulate":
        episode = result.get("result", {})
        return result.get("delivery_success") is (episode.get("status") == "win")
    if name == "reschedule":
        return (not result.get("success") or
                result.get("assignment_count") == result.get("expected_parcel_count"))
    if name == "query_risk":
        probability = result.get("probability")
        return result.get("success") is True and isinstance(probability, (int, float)) \
            and 0 <= probability <= 1
    return False


def evaluate_case(case):
    started = time.perf_counter()
    try:
        dispatched = dispatch_request(case["prompt"])
        tool_log = dispatched.get("tool_log", [])
        actual_tools = [entry.get("tool") for entry in tool_log]
        selection_ok = actual_tools == case["expected_tools"]
        expected_args = case.get("expected_arguments", {})
        actual_args = tool_log[0].get("arguments", {}) if tool_log else {}
        arguments_ok = all(actual_args.get(key) == value
                           for key, value in expected_args.items())
        execution_ok = bool(tool_log) and all(_tool_success(entry) for entry in tool_log)
        consistency_ok = bool(tool_log) and all(_result_consistent(entry) for entry in tool_log)
        entry = {
            "id": case["id"],
            "category": case["category"],
            "prompt": case["prompt"],
            "expected_tools": case["expected_tools"],
            "actual_tools": actual_tools,
            "tool_selection_correct": selection_ok,
            "expected_arguments": expected_args,
            "actual_arguments": actual_args,
            "arguments_correct": arguments_ok,
            "tool_execution_success": execution_ok,
            "result_consistent": consistency_ok,
            "passed": selection_ok and arguments_ok and execution_ok and consistency_ok,
            "dispatcher_success": dispatched.get("success", False),
            "response": dispatched.get("response"),
            "tool_log": tool_log,
            "dispatcher_error": dispatched.get("error"),
            "response_time_seconds": round(time.perf_counter() - started, 3),
        }
    except Exception as exc:
        entry = {
            "id": case["id"],
            "category": case["category"],
            "prompt": case["prompt"],
            "expected_tools": case["expected_tools"],
            "actual_tools": [],
            "tool_selection_correct": False,
            "expected_arguments": case.get("expected_arguments", {}),
            "actual_arguments": {},
            "arguments_correct": False,
            "tool_execution_success": False,
            "result_consistent": False,
            "passed": False,
            "dispatcher_success": False,
            "response": None,
            "tool_log": [],
            "dispatcher_error": f"{type(exc).__name__}: {exc}",
            "response_time_seconds": round(time.perf_counter() - started, 3),
        }
    return entry


def _save(entries, *, complete=False):
    categories = defaultdict(list)
    for entry in entries:
        categories[entry["category"]].append(entry)
    summary = {
        "completed_cases": len(entries),
        "total_cases": len(EVALUATION_CASES),
        "passed_cases": sum(entry["passed"] for entry in entries),
        "tool_selection_accuracy": (
            sum(entry["tool_selection_correct"] for entry in entries) / len(entries)
            if entries else 0.0
        ),
        "argument_accuracy": (
            sum(entry["arguments_correct"] for entry in entries) / len(entries)
            if entries else 0.0
        ),
        "tool_execution_rate": (
            sum(entry["tool_execution_success"] for entry in entries) / len(entries)
            if entries else 0.0
        ),
        "result_consistency_rate": (
            sum(entry["result_consistent"] for entry in entries) / len(entries)
            if entries else 0.0
        ),
        "by_category": {
            category: {
                "completed": len(group),
                "passed": sum(row["passed"] for row in group),
            }
            for category, group in categories.items()
        },
        "complete": complete,
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps({
        "model": "qwen3:4b",
        "evaluation_version": EVALUATION_VERSION,
        "evaluation": "project-aligned natural-language cases",
        "summary": summary,
        "cases": entries,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def run_evaluation(limit=None):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if RESULTS_FILE.exists():
        try:
            saved = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
            entries = (
                saved.get("cases", [])
                if saved.get("evaluation_version") == EVALUATION_VERSION
                else []
            )
        except (json.JSONDecodeError, OSError):
            entries = []
    else:
        entries = []
    completed = {entry["id"] for entry in entries if entry.get("passed")}
    pending = [case for case in EVALUATION_CASES if case["id"] not in completed]
    if limit is not None:
        pending = pending[:limit]

    print(f"Model: qwen3:4b | Completed: {len(completed)}/{len(EVALUATION_CASES)}")
    print(f"Results: {RESULTS_FILE}")
    for case in pending:
        print(f"Running case {case['id']}/{len(EVALUATION_CASES)} ({case['category']})…", flush=True)
        result = evaluate_case(case)
        entries = [entry for entry in entries if entry["id"] != result["id"]]
        entries.append(result)
        entries.sort(key=lambda entry: entry["id"])
        summary = _save(entries)
        print(
            f"  passed={result['passed']} tool={result['actual_tools']} "
            f"time={result['response_time_seconds']}s "
            f"progress={summary['passed_cases']}/{summary['completed_cases']}",
            flush=True,
        )

    complete = len({entry["id"] for entry in entries}) == len(EVALUATION_CASES)
    summary = _save(entries, complete=complete)
    print(json.dumps(summary, indent=2))
    print(f"Saved: {RESULTS_FILE}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Run at most N pending cases.")
    args = parser.parse_args()
    run_evaluation(args.limit)
