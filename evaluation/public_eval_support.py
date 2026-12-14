"""Shared manifest scoring helpers for public source-dataset evaluations.

The evaluated agent only receives ``image_path`` and ``text``.  The scoring
metadata in a manifest is consumed after rollout and is never forwarded to a
model or tool environment.
"""

from __future__ import annotations
import re
from collections import defaultdict
from typing import Any, Callable, Iterable


def _as_text(value: Any) -> str:
    if isinstance(value, list):
        return _as_text(value[-1]) if value else ""
    return str(value or "")


def _braced_content(text: str, marker: str, start: int) -> str | None:
    if start < 0:
        return None
    position = start + len(marker)
    depth = 1
    for index in range(position, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[position:index]
    return None


def _last_braced_content(text: str, marker: str) -> str | None:
    return _braced_content(text, marker, text.rfind(marker))


def _answer_tag_or_raw(value: Any) -> str:
    text = _as_text(value).strip().replace("\x08ox", "\\box")
    answer_tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if answer_tags:
        return answer_tags[-1].strip()
    return text


def extract_final_text(value: Any) -> str:
    """Read a wrapped final answer while preserving ordinary OCR/math text."""
    raw = _as_text(value).strip().replace("\x08ox", "\\box")
    text = _answer_tag_or_raw(raw)
    stripped = text.strip()
    if stripped.startswith("\\boxed{"):
        boxed = _braced_content(stripped, "\\boxed{", 0)
        if boxed is not None:
            text = boxed.strip()
    elif "\\boxed{" in raw:
        # Released agents sometimes omit </answer> or put prose before the
        # final box. The last complete box is their conventional final answer.
        boxed = _last_braced_content(raw, "\\boxed{")
        if boxed is not None:
            text = boxed.strip()
    return re.sub(r"\s+", " ", text).strip()


def normalize_yes_no(value: Any) -> str:
    text = extract_final_text(value).lower().strip()
    exact = re.fullmatch(r"\s*(yes|no)\s*", text)
    if exact:
        return exact.group(1)
    boxed = re.search(r"\\boxed\s*\{\s*(yes|no)\s*\}", text)
    if boxed:
        return boxed.group(1)
    matches = re.findall(r"\b(yes|no)\b", text)
    return matches[-1] if matches else ""


def score_prediction(row: dict[str, Any], prediction: Any) -> dict[str, Any]:
    """Apply the source dataset's deterministic local scoring policy."""
    scoring = dict(row.get("scoring", {}))
    kind = str(scoring.get("kind", "exact"))
    official_score = bool(scoring.get("official_score", True))
    gold = str(row.get("label", ""))
    if kind == "yes_no":
        normalized_prediction = normalize_yes_no(prediction)
        normalized_gold = normalize_yes_no(gold)
        correct = bool(normalized_prediction) and normalized_prediction == normalized_gold
    elif kind == "ocrbench":
        normalized_prediction = _answer_tag_or_raw(prediction).lower().replace("\n", " ").strip()
        answers = [str(answer) for answer in scoring.get("answers", [gold])]
        if str(scoring.get("question_type", "")) == "Handwritten Mathematical Expression Recognition":
            normalized_prediction = normalized_prediction.replace(" ", "")
            answers = [answer.lower().replace("\n", " ").replace(" ", "").strip() for answer in answers]
        else:
            answers = [answer.lower().replace("\n", " ").strip() for answer in answers]
        normalized_gold = " | ".join(answers)
        correct = any(answer and answer in normalized_prediction for answer in answers)
    else:
        raise ValueError(f"Unsupported scoring policy: {kind}")

    return {
        "kind": kind,
        "official_score": official_score,
        "normalized_prediction": normalized_prediction,
        "normalized_gold": normalized_gold,
        "correct": correct,
    }


def score_rollout_records(
    manifest_rows: Iterable[dict[str, Any]],
    rollout_records: Iterable[dict[str, Any]],
    prediction_getter: Callable[[dict[str, Any]], Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join rollout output with hidden scoring metadata and summarize it."""
    expected = list(manifest_rows)
    by_id = {str(record.get("question_id", record.get("id"))): record for record in rollout_records}
    scored: list[dict[str, Any]] = []
    policy_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "scored": 0, "correct": 0})
    official_total = 0
    official_correct = 0

    for row in expected:
        item_id = str(row["question_id"])
        output = by_id.get(item_id)
        if output is None:
            continue
        prediction = prediction_getter(output)
        assessed = score_prediction(row, prediction)
        kind = str(assessed["kind"])
        policy_totals[kind]["total"] += 1
        if assessed["correct"] is not None:
            policy_totals[kind]["scored"] += 1
            policy_totals[kind]["correct"] += int(bool(assessed["correct"]))
        if assessed["official_score"] and assessed["correct"] is not None:
            official_total += 1
            official_correct += int(bool(assessed["correct"]))
        scored.append(
            {
                "id": item_id,
                "source_id": row.get("source_id", item_id),
                "gold": row.get("label"),
                "prediction": prediction,
                "normalized_prediction": assessed["normalized_prediction"],
                "normalized_gold": assessed["normalized_gold"],
                "correct": assessed["correct"],
                "scoring_kind": kind,
                "official_score": assessed["official_score"],
                "category": row.get("category", "unknown"),
                "metadata": row.get("metadata", {}),
            }
        )

    scored_total = sum(item["scored"] for item in policy_totals.values())
    correct = sum(item["correct"] for item in policy_totals.values())
    policy_report = {
        name: {
            **counts,
            "accuracy": counts["correct"] / counts["scored"] if counts["scored"] else None,
        }
        for name, counts in sorted(policy_totals.items())
    }
    return scored, {
        "total": len(expected),
        "completed": len(by_id),
        "missing": len(expected) - len(by_id),
        "scored": scored_total,
        "correct": correct,
        "accuracy": correct / scored_total if scored_total else None,
        "official_scored": official_total,
        "official_correct": official_correct,
        "official_accuracy": official_correct / official_total if official_total else None,
        "by_policy": policy_report,
    }


def hallusionbench_official_style_score(
    scored_rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Compute HallusionBench grouping metrics on the supplied rows.

    Each row must carry the original HallusionBench fields in ``metadata``.
    The result is official-style because a subset cannot reproduce the full
    benchmark leaderboard metrics when members of a pair/figure are absent.
    """
    rows = [row for row in scored_rows if row.get("correct") is not None]
    required = {
        "category",
        "subcategory",
        "visual_input",
        "set_id",
        "figure_id",
        "question_id",
    }
    for row in rows:
        metadata = row.get("metadata", {})
        missing = required - set(metadata)
        if missing:
            raise ValueError(
                f"HallusionBench row {row.get('id')} misses source metadata: {sorted(missing)}"
            )

    def strict_group_accuracy(
        items: list[dict[str, Any]], fields: tuple[str, ...]
    ) -> dict[str, Any]:
        groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            metadata = item["metadata"]
            key = tuple(str(metadata[field]) for field in fields)
            groups[key].append(item)
        correct = sum(
            all(bool(entry["correct"]) for entry in group)
            for group in groups.values()
        )
        total = len(groups)
        return {
            "correct": correct,
            "total": total,
            "accuracy": round(100 * correct / total, 2) if total else None,
        }

    def row_accuracy(items: list[dict[str, Any]]) -> dict[str, Any]:
        correct = sum(bool(item["correct"]) for item in items)
        total = len(items)
        return {
            "correct": correct,
            "total": total,
            "accuracy": round(100 * correct / total, 2) if total else None,
        }

    a_correct = sum(bool(row["correct"]) for row in rows)
    easy_rows = [
        row for row in rows if str(row["metadata"]["visual_input"]) != "2"
    ]
    hard_rows = [
        row for row in rows if str(row["metadata"]["visual_input"]) == "2"
    ]
    pair_fields = ("category", "subcategory", "set_id", "question_id")
    figure_fields = ("category", "subcategory", "set_id", "figure_id")
    return {
        "metric": "hallusionbench_official_style_on_supplied_subset",
        "scope_warning": (
            "These metrics are leaderboard-comparable only when supplied rows "
            "contain the complete official HallusionBench input."
        ),
        "aAcc": {
            "correct": a_correct,
            "total": len(rows),
            "accuracy": round(100 * a_correct / len(rows), 2) if rows else None,
        },
        "qAcc": strict_group_accuracy(rows, pair_fields),
        "fAcc": strict_group_accuracy(rows, figure_fields),
        "easy_aAcc": row_accuracy(easy_rows),
        "hard_aAcc": row_accuracy(hard_rows),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows if row.get("correct") is not None]
    correct = sum(bool(row["correct"]) for row in scored)
    return {
        "n": len(rows),
        "scored": len(scored),
        "correct": correct,
        "accuracy": round(100 * correct / len(scored), 2) if scored else None,
    }


def grouped(
    rows: list[dict[str, Any]], key: Callable[[dict[str, Any]], Any]
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(key(row))].append(row)
    return {name: summarize(items) for name, items in sorted(groups.items())}


def ocrbench_score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category = grouped(rows, lambda row: row.get("category", "unknown"))
    recognition = (
        "Regular Text Recognition",
        "Irregular Text Recognition",
        "Artistic Text Recognition",
        "Handwriting Recognition",
        "Digit String Recognition",
        "Non-Semantic Text Recognition",
    )

    def correct(category: str) -> int:
        return int(by_category.get(category, {}).get("correct", 0))

    components = {
        "Text Recognition": sum(correct(category) for category in recognition),
        "Scene Text-centric VQA": correct("Scene Text-centric VQA"),
        "Doc-oriented VQA": correct("Doc-oriented VQA"),
        "Key Information Extraction": correct("Key Information Extraction"),
        "Handwritten Mathematical Expression Recognition": correct(
            "Handwritten Mathematical Expression Recognition"
        ),
    }
    return {
        "metric": "OCRBench official score",
        "score": sum(bool(row["correct"]) for row in rows),
        "max_score": len(rows),
        "components": components,
        "by_category": by_category,
    }
