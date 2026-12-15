"""Stamped experiment artifacts and explicitly defined confidence intervals."""
import csv
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import t

from src.branding import team_stamp
from src.world import ROOT

RESULTS = ROOT / "results"


def write_json(relative_path, data):
    path = RESULTS / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"team_stamp": team_stamp(), **data}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def write_csv(relative_path, rows):
    path = RESULTS / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty experiment table.")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, ["team_stamp"] + [field for field in fields if field != "team_stamp"])
        writer.writeheader()
        for row in rows:
            values = {key: json.dumps(value) if isinstance(value, (list, dict, tuple)) else value
                      for key, value in row.items()}
            writer.writerow({"team_stamp": team_stamp(), **values})
    return path


def mean_ci95(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0, "mean": None, "low": None, "high": None, "method": "Student t, 95%"}
    mean = float(values.mean())
    half = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / sqrt(len(values))) if len(values) > 1 else None
    return {"n": len(values), "mean": mean, "low": None if half is None else mean - half,
            "high": None if half is None else mean + half, "method": "Student t, 95%"}


def wilson95(successes, total):
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("Wilson interval needs 0 <= successes <= total and total > 0.")
    z = 1.959963984540054
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    half = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return {"count": successes, "n": total, "rate": rate, "low": max(0, center - half),
            "high": min(1, center + half), "method": "Wilson score, 95%"}
