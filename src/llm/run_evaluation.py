"""Run the ten dispatcher test requests and record every LLM failure.

For each request we save: the tool the LLM chose (and whether it was wrong),
the raw arguments it produced, the values it invented (not in the request),
values it got wrong, what validation rejected, and what finally ran.

    python -m src.llm.run_evaluation            # needs Ollama + qwen3:4b
    python -m src.llm.run_evaluation --offline  # rule-based parser only (labelled)
"""

import argparse
import json
import time

from src.branding import team_stamp
from src.llm import dispatcher
from src.llm.evaluation_cases import EVALUATION_CASES
from src.world import ROOT

RESULTS_FILE = ROOT / "results" / "experiments" / "llm_project_evaluation.json"
OFFLINE_FILE = ROOT / "results" / "experiments" / "llm_project_evaluation_offline.json"


def _matches(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            _matches(actual.get(key), value) for key, value in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and sorted(actual) == sorted(expected)
    return actual == expected


def evaluate_case(case):
    started = time.perf_counter()
    outcome = dispatcher.dispatch_request(case["prompt"])
    entry = (outcome.get("tool_log") or [{}])[0]
    llm_tool = entry.get("llm_tool") or entry.get("tool")
    raw = entry.get("llm_arguments") if entry.get("llm_arguments") is not None else entry.get("arguments", {})
    raw = raw if isinstance(raw, dict) else {}
    expected = case["expected_arguments"]
    wrong_values = {key: {"llm": raw.get(key), "expected": value}
                    for key, value in expected.items() if not _matches(raw.get(key), value)}
    rejected = not entry.get("valid", False)
    final = entry.get("arguments", {})
    if case.get("expect_rejected"):
        correct = rejected
    else:
        correct = (not rejected and entry.get("tool") == case["expected_tool"]
                   and _matches(final, expected))
    return {
        "id": case["id"], "prompt": case["prompt"],
        "expected_tool": case["expected_tool"], "llm_tool": llm_tool,
        "expected_arguments": expected,
        "wrong_tool": llm_tool != case["expected_tool"],
        "llm_arguments": raw,
        "invented_values": entry.get("ungrounded_values_removed", {}),
        "wrong_values": wrong_values,
        "first_attempt_error": entry.get("first_attempt_error"),
        "retried": "llm_retry" in entry,
        "rejected_by_validation": rejected,
        "validation_error": entry.get("validation_error"),
        "executed_tool": None if rejected else entry.get("tool"),
        "executed_arguments": None if rejected else final,
        "rule_tool": entry.get("rule_tool"),
        "expect_rejected": bool(case.get("expect_rejected")),
        "correct_after_safeguards": correct,
        "response": outcome.get("response") or outcome.get("error"),
        "llm_mode": outcome.get("llm_mode"),
        "response_time_seconds": round(time.perf_counter() - started, 2),
    }


def summarise(rows):
    return {
        "cases": len(rows),
        "wrong_tool": [row["id"] for row in rows if row["wrong_tool"]],
        "invented_values": [row["id"] for row in rows if row["invented_values"]],
        "wrong_values": [row["id"] for row in rows if row["wrong_values"]],
        "first_attempt_invalid": [row["id"] for row in rows if row["first_attempt_error"]],
        "rejected_by_validation": [row["id"] for row in rows if row["rejected_by_validation"]],
        "correct_after_safeguards": sum(row["correct_after_safeguards"] for row in rows),
        "mean_response_time_seconds": round(sum(r["response_time_seconds"] for r in rows) / len(rows), 2),
    }


def run_evaluation(offline=False):
    if not offline and not dispatcher.ollama_available():
        print(f"Ollama or {dispatcher.MODEL} is not available; nothing was run. "
              f"Start Ollama and run `ollama pull {dispatcher.MODEL}`, or use --offline.")
        return None
    if offline:
        def unavailable(**_):
            raise ConnectionError("offline evaluation: Ollama not used")
        dispatcher.ollama.chat = unavailable
    rows = []
    for case in EVALUATION_CASES:
        print(f"Case {case['id']}: {case['prompt']}", flush=True)
        row = evaluate_case(case)
        rows.append(row)
        print(f"  llm tool={row['llm_tool']} wrong={row['wrong_tool']} "
              f"invented={row['invented_values']} rejected={row['rejected_by_validation']}", flush=True)
    summary = summarise(rows)
    path = OFFLINE_FILE if offline else RESULTS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "team_stamp": team_stamp(),
        "model": "rule-based parser (offline)" if offline else dispatcher.MODEL,
        "evaluation": "10 plain-language control-tower requests",
        "summary": summary, "cases": rows,
    }, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(team_stamp())
    print(json.dumps(summary, indent=2))
    print("Saved", path)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    run_evaluation(parser.parse_args().offline)
