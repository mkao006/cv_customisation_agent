"""How far the LLM judge agrees with a human.

    uv run python -m evaluation.calibration data/eval_results/<run>/claims_to_label.csv

Fill the "human" column with yes (supported) or no (not supported) first, ideally
without looking at the "judge" column.
"""

import csv
import sys
from typing import List

YES, NO = {"yes", "y", "true", "1"}, {"no", "n", "false", "0"}


def cohen_kappa(a: List[bool], b: List[bool]) -> float:
    """Agreement beyond chance: 1 is perfect, 0 is no better than chance."""
    if not a or len(a) != len(b):
        raise ValueError("Need two label lists of the same, non-zero length")
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    p_a, p_b = sum(a) / len(a), sum(b) / len(b)
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def report(path: str) -> str:
    human, judge = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            label = row["human"].strip().lower()
            if label in YES | NO:
                human.append(label in YES)
                judge.append(row["judge"].strip().lower() in YES)
    bad = human.count(False)
    caught = sum(not h and not j for h, j in zip(human, judge))
    false_alarms = sum(h and not j for h, j in zip(human, judge))
    return (
        f"{len(human)} labelled claims, kappa {cohen_kappa(human, judge):.2f}\n"
        f"Unsupported claims the judge caught: {caught} of {bad}\n"
        f"False alarms: {false_alarms} of {human.count(True)}"
    )


if __name__ == "__main__":
    print(report(sys.argv[1]))
