"""Per-dataset scoring helpers."""

import ast
from collections import defaultdict
import re
from typing import Optional
from types import SimpleNamespace

YES_NO = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def relaxed_correctness(
    target: str, prediction: str, max_relative_change: float = 0.05
) -> bool:
    """Calculates relaxed correctness.

    The correctness tolerates certain error ratio defined by max_relative_change.
    See https://arxiv.org/pdf/2203.10244.pdf, end of section 5.1:
    “Following Methani et al. (2020), we use a relaxed accuracy measure for the
    numeric answers to allow a minor inaccuracy that may result from the automatic
    data extraction process. We consider an answer to be correct if it is within
    5% of the gold answer. For non-numeric answers, we still need an exact match
    to consider an answer to be correct.”

    Args:
      target: Target string.
      prediction: Predicted string.
      max_relative_change: Maximum relative change.

    Returns:
      Whether the prediction was correct given the specified tolerance.
    """

    def _to_float(text: str) -> Optional[float]:
        try:
            if text.endswith("%"):
                # Convert percentages to floats.
                return float(text.rstrip("%")) / 100.0
            else:
                return float(text)
        except ValueError:
            return None

    prediction = str(prediction)
    target = str(target)
    prediction_float = _to_float(prediction)
    target_float = _to_float(target)
    if prediction_float is not None and target_float:
        relative_change = abs(prediction_float - target_float) / abs(target_float)
        return relative_change <= max_relative_change
    else:
        return prediction.lower() == target.lower()


def normalize(value: object) -> str | None:
    match = YES_NO.search(str(value or ""))
    return match.group(1).lower() if match else None


def metrics(rows: list[tuple[str | None, str | None]]) -> dict[str, object]:
    tp = tn = fp = fn = invalid = 0
    for prediction, reference in rows:
        if prediction not in {"yes", "no"} or reference not in {"yes", "no"}:
            invalid += 1
        elif prediction == "yes" and reference == "yes":
            tp += 1
        elif prediction == "no" and reference == "no":
            tn += 1
        elif prediction == "yes" and reference == "no":
            fp += 1
        else:
            fn += 1

    total = len(rows)
    valid = total - invalid
    accuracy = (tp + tn) / total if total else None
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    yes_ratio = (tp + fp) / valid if valid else None
    return {
        "total": total,
        "valid": valid,
        "invalid": invalid,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": yes_ratio,
    }


POPE = SimpleNamespace(normalize=normalize, metrics=metrics)


def chartqa_hit(row, matcher):
    reference = row.get("reference")
    if isinstance(reference, str):
        try:
            parsed = ast.literal_eval(reference)
        except (SyntaxError, ValueError):
            parsed = None
        references = parsed if isinstance(parsed, list) else [reference]
    elif isinstance(reference, list):
        references = reference
    else:
        references = [reference]
    prediction = str(row.get("prediction", "")).strip()
    return any(matcher(target, prediction) for target in references)


def percentage(values):
    values = list(values)
    if not values:
        raise ValueError("Cannot score an empty group")
    return 100.0 * sum(values) / len(values)


def hallusion_scores(records):
    figures = defaultdict(list)
    questions = defaultdict(list)
    for row in records:
        parts = str(row["index"]).split("_")
        if len(parts) < 6:
            raise ValueError(f"Unexpected HallusionBench index: {row['index']}")
        category = str(row.get("metadata", {}).get("l2-category", ""))
        figures[f"{category}_{parts[3]}_{parts[4]}"].append(row["correct"])
        questions[f"{category}_{parts[3]}_{parts[5]}"].append(row["correct"])
    aacc = percentage(row["correct"] for row in records)
    facc = percentage(all(group) for group in figures.values())
    qacc = percentage(all(group) for group in questions.values())
    return {
        "aAcc": aacc,
        "fAcc": facc,
        "qAcc": qacc,
        "leaderboard_Avg": (aacc + facc + qacc) / 3,
        "figures": len(figures),
        "question_pairs": len(questions),
    }


def pope_scores(records):
    categories = defaultdict(list)
    for row in records:
        pair = (
            POPE.normalize(row.get("prediction")),
            POPE.normalize(row.get("reference")),
        )
        for category in str(row.get("metadata", {}).get("category", "")).split(","):
            if category.strip():
                categories[category.strip().lower()].append(pair)
    details = {
        category: POPE.metrics(rows) for category, rows in sorted(categories.items())
    }
    pooled = POPE.metrics([pair for rows in categories.values() for pair in rows])
    return {"by_category": details, "pooled": pooled}
