"""Fill the dispatcher part of the Word report from the saved LLM evaluation.

Updates, in Project_Smart_City_Delivery_Control_Tower_Report_updated.docx:
Table 10 (dispatcher test), the "Failure analysis" paragraph and Fig. 9.
It runs only when the Qwen evaluation (results/experiments/
llm_project_evaluation.json) exists; the offline parser's run is not used.

    python -m src.word_report
"""
import io
import json

from src.world import ROOT

REPORT = ROOT / "Project_Smart_City_Delivery_Control_Tower_Report_updated.docx"
EVALUATION = ROOT / "results" / "experiments" / "llm_project_evaluation.json"
TRACE = ROOT / "results" / "figures" / "dispatcher_trace.png"
# A real screenshot of the Ask Delivery AI window, if one was saved, is used
# for Fig. 9 instead of the drawn trace.
SCREENSHOT = ROOT / "results" / "figures" / "dispatcher_screenshot.png"


def _set_text(paragraph, text):
    runs = paragraph.runs or [paragraph.add_run("")]
    runs[0].text = text
    runs[0].font.highlight_color = None
    for run in runs[1:]:
        run._r.getparent().remove(run._r)


def _values(values):
    """'a=1, b=2'; evidence entries are grouped: 'evidence weather, congestion = False'."""
    plain = [f"{key}={value}" for key, value in values.items() if not key.startswith("evidence.")]
    grouped = {}
    for key, value in values.items():
        if key.startswith("evidence."):
            grouped.setdefault(value, []).append(key.split(".", 1)[1])
    plain += [f"evidence {', '.join(names)} = {value}" for value, names in grouped.items()]
    return ", ".join(plain)


def failure_analysis(data):
    summary, cases = data["summary"], {c["id"]: c for c in data["cases"]}
    parts = [f"Failure analysis ({data['model']}, {summary['cases']} requests, mean response "
             f"{summary['mean_response_time_seconds']} s)."]
    if summary["wrong_tool"]:
        items = []
        for number in summary["wrong_tool"]:
            case = cases[number]
            fixed = ("validation rejected it and the retry chose " + str(case["executed_tool"])
                     if case["first_attempt_error"] else "it ran")
            items.append(f"#{number} chose {case['llm_tool']} instead of {case['expected_tool']} ({fixed})")
        parts.append("Wrong tool: " + "; ".join(items) + ".")
    else:
        parts.append("Wrong tool: none; the LLM picked the expected tool for all ten requests.")
    if summary["invented_values"]:
        parts.append(f"Invented values in {len(summary['invented_values'])}/{summary['cases']} requests, "
                     "all removed by grounding before execution: " + "; ".join(
                         f"#{n} {_values(cases[n]['invented_values'])}" for n in summary["invented_values"]) + ".")
    else:
        parts.append("Invented values: none.")
    first = [n for n in summary.get("first_attempt_invalid", []) if cases[n]["first_attempt_error"]]
    if first:
        parts.append("Invalid first calls, sent back once with the validation error: " + "; ".join(
            f"#{n} ({cases[n]['first_attempt_error'].rstrip('.')})" for n in first) + ".")
    for number, case in cases.items():
        if case["correct_after_safeguards"] or case["expect_rejected"] or case["rejected_by_validation"]:
            continue
        executed = case.get("executed_arguments") or {}
        from src.llm.evaluation_cases import EVALUATION_CASES
        expected = next((c["expected_arguments"] for c in EVALUATION_CASES if c["id"] == number), {})
        missing = [key for key in expected if key not in executed]
        detail = (f"the retry dropped {', '.join(missing)}, so the tool ran without it"
                  if missing else "the executed arguments differ from the request")
        parts.append(f"Remaining error: #{number} ({case['prompt']}) {detail}.")
    for number in summary["rejected_by_validation"]:
        case = cases[number]
        note = "as intended (stop 9 does not exist)" if case["expect_rejected"] else "although it was valid"
        parts.append(f"#{number} was stopped by validation {note}, so nothing ran.")
    parts.append(f"Correct after the safeguards: {summary['correct_after_safeguards']}/{summary['cases']}. "
                 "These are ten known requests; other phrasings, languages and adversarial input are not tested.")
    return " ".join(parts)


def update_report(report=REPORT):
    if not EVALUATION.exists() or not report.exists():
        print("Word report not updated: run python -m src.llm.run_evaluation with Ollama first.")
        return None
    data = json.loads(EVALUATION.read_text(encoding="utf-8"))
    if data.get("evaluation") != "10 plain-language control-tower requests":
        print("Word report not updated: the saved LLM evaluation has an old format; rerun it.")
        return None
    try:
        from docx import Document
    except ImportError:
        print("Word report not updated: python-docx is missing. Run "
              "python -m pip install -r requirements.txt once.")
        return None
    from PIL import Image

    document = Document(report)
    table = next(t for t in document.tables
                 if [c.text.strip() for c in t.rows[0].cells][:3] == ["#", "Request", "Expected"])
    for row, case in zip(table.rows[1:], data["cases"]):
        chosen = case["llm_tool"] + (" (wrong)" if case["wrong_tool"] else "")
        notes = []
        if case["invented_values"]:
            notes.append("invented " + _values(case["invented_values"]))
        if case["wrong_values"] and not case["wrong_tool"]:
            notes.append("first call: " + ", ".join(
                f"{key} given as {item['llm']!r}" for key, item in case["wrong_values"].items())
                + (" (fixed on retry)" if case["correct_after_safeguards"] else ""))
        if not case["correct_after_safeguards"] and not case["rejected_by_validation"]:
            from src.llm.evaluation_cases import EVALUATION_CASES
            expected = next((c["expected_arguments"] for c in EVALUATION_CASES if c["id"] == case["id"]), {})
            lost = [key for key in expected if key not in (case.get("executed_arguments") or {})]
            if lost:
                notes.append("retry dropped " + ", ".join(lost))
        if case["rejected_by_validation"]:
            notes.append("rejected by validation" + (" (correct: stop 9 does not exist)"
                                                     if case["expect_rejected"] else ""))
        values = (case["id"], case["prompt"], case["expected_tool"], chosen, "; ".join(notes) or "-")
        for cell, text in zip(row.cells, values):
            _set_text(cell.paragraphs[0], str(text))
    paragraphs = document.paragraphs
    analysis = next(p for p in paragraphs if p.text.startswith("Failure analysis"))
    _set_text(analysis, failure_analysis(data))
    caption = next(p for p in paragraphs if p.text.startswith("Fig. 9."))
    picture = SCREENSHOT if SCREENSHOT.exists() else TRACE
    if picture == SCREENSHOT:
        _set_text(caption, f"Fig. 9. Ask Delivery AI ({data['model']}): request, selected tool, validated "
                           "arguments, tool result and the values removed by grounding.")
    else:
        _set_text(caption, f"Fig. 9. Dispatcher trace ({data['model']}): request, chosen tool, removed "
                           "values, validation and answer.")
    if picture.exists():
        figure_table = caption._p.getprevious()
        blip = figure_table.xpath(".//a:blip")[0]
        rid = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
        blob = picture.read_bytes()
        document.part.related_parts[rid]._blob = blob
        width, height = Image.open(io.BytesIO(blob)).size
        for node in figure_table.xpath(".//wp:extent") + figure_table.xpath(".//a:ext"):
            if node.get("cx"):
                node.set("cy", str(int(int(node.get("cx")) * height / width)))
    document.save(report)
    print("Updated", report)
    return report


if __name__ == "__main__":
    update_report()
