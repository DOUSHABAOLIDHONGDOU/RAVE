"""Shared manifest scoring helpers for public source-dataset evaluations.

The evaluated agent only receives ``image_path`` and ``text``.  The scoring
metadata in a manifest is consumed after rollout and is never forwarded to a
model or tool environment.
"""

from __future__ import annotations

import ast
import json
import re
import string
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable


OPTION_LETTERS = string.ascii_uppercase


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


def normalize_text(value: Any) -> str:
    return extract_final_text(value).lower().strip(" .")


def normalize_option(value: Any, letters: str = OPTION_LETTERS) -> str:
    text = extract_final_text(value).upper().strip()
    exact = re.fullmatch(r"\(?\s*([A-Z])\s*\)?", text)
    if exact and exact.group(1) in letters:
        return exact.group(1)
    # Released visual agents commonly return ``C. choice text``.  The leading
    # label is the explicit answer and must take precedence over isolated
    # A-D tokens that may occur later inside the choice text.
    leading = re.match(r"^\s*\(?([A-Z])\)?(?:\s*[.:)]|\s*$)", text)
    if leading and leading.group(1) in letters:
        return leading.group(1)
    matches = re.findall(
        r"(?:FINAL\s+ANSWER|ANSWER|OPTION|CHOICE|FINAL)"
        r"\s*(?:IS\s*|:\s*)?\(?\s*([A-Z])\s*\)?\b",
        text,
    )
    if matches:
        candidate = matches[-1].upper()
        if candidate in letters:
            return candidate
    matches = re.findall(r"\(\s*([A-Z])\s*\)", text)
    if matches:
        candidate = matches[-1].upper()
        if candidate in letters:
            return candidate
    matches = re.findall(r"\b([A-Z])\b", text)
    if matches:
        candidate = matches[-1].upper()
        if candidate in letters:
            return candidate
    return ""


def infer_option_from_choice_text(value: Any, question: str, letters: str) -> str:
    """Mirror VLMEvalKit's deterministic unique choice-text fallback."""
    choices: dict[str, str] = {}
    matches = list(
        re.finditer(
            r"(?m)^\s*(?:\(([A-Z])\)|([A-Z])[.)])\s*",
            question.upper(),
        )
    )
    for index, match in enumerate(matches):
        letter = match.group(1) or match.group(2)
        if letter not in letters:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(question)
        choice = question[match.end():end].strip().splitlines()[0].strip(" .")
        if choice:
            choices[letter] = choice.lower()
    answer = extract_final_text(value).lower()
    if not choices or len(answer) > 2 * sum(len(choice) for choice in choices.values()):
        return ""
    candidates = [letter for letter, choice in choices.items() if choice in answer]
    return candidates[0] if len(candidates) == 1 else ""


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


def _chartqa_relaxed_correct(gold: str, prediction: str) -> bool:
    def as_float(value: str) -> float | None:
        try:
            return float(value.rstrip("%")) / 100.0 if value.endswith("%") else float(value)
        except ValueError:
            return None

    gold_value = as_float(gold)
    prediction_value = as_float(prediction)
    if prediction_value is not None and gold_value:
        return abs(prediction_value - gold_value) / abs(gold_value) <= 0.05
    return prediction.lower() == gold.lower()


def _last_number(value: str) -> float | None:
    text = value.replace(",", "")
    fractions = re.findall(
        r"(?:\\frac\s*\{\s*([-+]?\d+(?:\.\d+)?)\s*\}\s*\{\s*([-+]?\d+(?:\.\d+)?)\s*\}|([-+]?\d+(?:\.\d+)?)\s*/\s*([-+]?\d+(?:\.\d+)?))",
        text,
    )
    if fractions:
        left, right, plain_left, plain_right = fractions[-1]
        numerator = float(left or plain_left)
        denominator = float(right or plain_right)
        return numerator / denominator if denominator else None
    numbers = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    return float(numbers[-1]) if numbers else None


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def _mathvista_normalize(
    value: Any,
    *,
    question_type: str,
    answer_type: str,
    choices: list[str],
    precision: int | None,
) -> str | None:
    """Apply MathVista's released answer normalization to a boxed final answer."""
    extraction = extract_final_text(value).strip()
    if question_type == "multi_choice":
        letters = OPTION_LETTERS[: len(choices)]
        option = normalize_option(extraction, letters)
        if option:
            return choices[letters.index(option)]
        if not choices:
            return None
        return min(choices, key=lambda choice: _edit_distance(extraction, choice))
    if answer_type in {"integer", "float"}:
        number = _last_number(extraction)
        if number is None:
            return None
        if answer_type == "integer":
            return str(int(number))
        return str(round(number, int(precision or 0)))
    if answer_type == "list":
        try:
            parsed = ast.literal_eval(extraction)
        except (SyntaxError, ValueError):
            return extraction or None
        return str(parsed)
    return extraction or None


def score_prediction(row: dict[str, Any], prediction: Any) -> dict[str, Any]:
    """Apply the source dataset's deterministic local scoring policy."""
    scoring = dict(row.get("scoring", {}))
    kind = str(scoring.get("kind", "exact"))
    official_score = bool(scoring.get("official_score", True))
    gold = str(row.get("label", ""))
    if kind == "exact" and re.fullmatch(r"[A-Z]", gold.strip().upper()):
        question = str(row.get("text", row.get("question", ""))).upper()
        option_letters = "".join(dict.fromkeys(re.findall(r"\(([A-Z])\)", question)))
        if len(option_letters) >= 2 and gold.strip().upper() in option_letters:
            # Legacy HR-Bench/MMStar manifests predate explicit scoring metadata.
            # Their single-letter labels and enumerated options are unambiguous MCQ.
            kind = "mcq"
            scoring["letters"] = option_letters

    if kind.startswith("unscored_"):
        return {
            "kind": kind,
            "official_score": False,
            "normalized_prediction": extract_final_text(prediction),
            "normalized_gold": gold,
            "correct": None,
        }

    if kind == "yes_no":
        normalized_prediction = normalize_yes_no(prediction)
        normalized_gold = normalize_yes_no(gold)
        correct = bool(normalized_prediction) and normalized_prediction == normalized_gold
    elif kind == "mcq":
        letters = str(scoring.get("letters", OPTION_LETTERS))
        normalized_prediction = normalize_option(prediction, letters)
        if not normalized_prediction:
            normalized_prediction = infer_option_from_choice_text(
                prediction,
                str(row.get("text", row.get("question", ""))),
                letters,
            )
        normalized_gold = normalize_option(gold, letters)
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
    elif kind == "chartqa_relaxed":
        normalized_prediction = extract_final_text(prediction)
        normalized_gold = gold.strip()
        correct = _chartqa_relaxed_correct(normalized_gold, normalized_prediction)
    elif kind == "mathvista":
        question_type = str(scoring.get("question_type", ""))
        answer_type = str(scoring.get("answer_type", ""))
        choices = [str(choice) for choice in scoring.get("choices", [])]
        precision_value = scoring.get("precision")
        precision = int(precision_value) if precision_value is not None else None
        normalized_prediction = _mathvista_normalize(
            prediction,
            question_type=question_type,
            answer_type=answer_type,
            choices=choices,
            precision=precision,
        )
        normalized_gold = _mathvista_normalize(
            gold,
            question_type=question_type,
            answer_type=answer_type,
            choices=choices,
            precision=precision,
        )
        correct = normalized_prediction is not None and normalized_prediction == normalized_gold
    else:
        normalized_prediction = normalize_text(prediction)
        normalized_gold = normalize_text(gold)
        correct = bool(normalized_prediction) and normalized_prediction == normalized_gold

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


def write_scored_artifacts(
    manifest_rows: Iterable[dict[str, Any]],
    rollout_records: Iterable[dict[str, Any]],
    prediction_getter: Callable[[dict[str, Any]], Any],
    output_path: Path,
) -> dict[str, Any]:
    scored, report = score_rollout_records(manifest_rows, rollout_records, prediction_getter)
    output_path.write_text(json.dumps(scored, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


MME_HALL_SUBTASKS = ("existence", "count", "position", "color")


def mme_hall_score(by_subtask: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Sum the four MME hallucination subtasks, each scored out of 200."""
    missing = [name for name in MME_HALL_SUBTASKS if name not in by_subtask]
    scores = {
        name: by_subtask[name].get("score")
        for name in MME_HALL_SUBTASKS
        if name in by_subtask
    }
    unavailable = [name for name, score in scores.items() if score is None]
    complete = not missing and not unavailable
    return {
        "metric": "MME-Hall Total",
        "subtasks": list(MME_HALL_SUBTASKS),
        "by_subtask": scores,
        "total": round(sum(float(score) for score in scores.values() if score is not None), 2)
        if complete
        else None,
        "max_score": 800,
        "complete": complete,
        "missing_subtasks": missing + unavailable,
    }


def mme_official_score(scored_rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Compute MME's Yes/No accuracy and paired-image accuracy+ aggregates."""
    rows = [row for row in scored_rows if row.get("correct") is not None]
    perception = {
        "existence", "count", "position", "color", "posters", "celebrity",
        "scene", "landmark", "artwork", "OCR",
    }
    cognition = {"commonsense_reasoning", "numerical_calculation", "text_translation", "code_reasoning"}

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"n": 0, "pairs": 0, "accuracy": None, "accuracy_plus": None, "score": None}
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            source_id = str(item.get("source_id", item.get("id", "")))
            pair_id = source_id.rsplit(":", 1)[0] if ":" in source_id else source_id
            groups[pair_id].append(item)
        accuracy = sum(bool(item["correct"]) for item in items) / len(items) * 100
        accuracy_plus = sum(all(bool(entry["correct"]) for entry in group) for group in groups.values()) / len(groups) * 100
        return {
            "n": len(items),
            "pairs": len(groups),
            "accuracy": round(accuracy, 2),
            "accuracy_plus": round(accuracy_plus, 2),
            "score": round(accuracy + accuracy_plus, 2),
        }

    by_subtask = {
        subtask: summarize([row for row in rows if str(row.get("metadata", {}).get("subtask", row.get("category"))) == subtask])
        for subtask in sorted({str(row.get("metadata", {}).get("subtask", row.get("category"))) for row in rows})
    }
    overall = summarize(rows)
    return {
        "metric": "mme_yes_no_official_style",
        **overall,
        "perception_score": round(sum(by_subtask[name]["score"] for name in perception if name in by_subtask), 2),
        "cognition_score": round(sum(by_subtask[name]["score"] for name in cognition if name in by_subtask), 2),
        "total_score": round(sum(value["score"] for value in by_subtask.values() if value["score"] is not None), 2),
        "mme_hall": mme_hall_score(by_subtask),
        "by_subtask": by_subtask,
    }


def yes_no_binary_score(scored_rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Summarize a released Yes/No set without changing its sample denominator."""
    rows = list(scored_rows)
    tp = tn = fp = fn = unknown = 0
    for row in rows:
        gold = normalize_yes_no(row.get("gold", ""))
        prediction = normalize_yes_no(row.get("normalized_prediction", ""))
        if prediction not in {"yes", "no"}:
            unknown += 1
        elif gold == "yes" and prediction == "yes":
            tp += 1
        elif gold == "no" and prediction == "no":
            tn += 1
        elif gold == "no" and prediction == "yes":
            fp += 1
        elif gold == "yes" and prediction == "no":
            fn += 1
    total = len(rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "metric": "released_yes_no_binary",
        "n": total,
        "accuracy": round(100 * (tp + tn) / total, 2) if total else None,
        "precision": round(100 * precision, 2),
        "recall": round(100 * recall, 2),
        "f1": round(100 * f1, 2),
        "unknown_predictions": unknown,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def amber_discriminative_official_score(
    scored_rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Compute AMBER discriminative metrics with ``No`` as the positive class.

    AMBER's released evaluator defines precision over predicted ``No`` answers
    and recall over gold ``No`` answers. This is the opposite positive-class
    convention from ordinary Yes/No VQA scoring, while accuracy is unchanged.
    """
    rows = list(scored_rows)

    def summarize(
        items: list[dict[str, Any]], f1_epsilon: float = 0.0001
    ) -> dict[str, Any]:
        true_no = true_yes = false_no = false_yes = 0
        unknown_gold_no = unknown_gold_yes = 0
        for row in items:
            gold = normalize_yes_no(row.get("gold", ""))
            prediction = normalize_yes_no(row.get("normalized_prediction", ""))
            if prediction not in {"yes", "no"}:
                if gold == "no":
                    unknown_gold_no += 1
                else:
                    unknown_gold_yes += 1
            elif gold == "no" and prediction == "no":
                true_no += 1
            elif gold == "yes" and prediction == "yes":
                true_yes += 1
            elif gold == "yes" and prediction == "no":
                false_no += 1
            elif gold == "no" and prediction == "yes":
                false_yes += 1
        total = len(items)
        precision = true_no / (true_no + false_no) if true_no + false_no else 0.0
        gold_no = true_no + false_yes + unknown_gold_no
        recall = true_no / gold_no if gold_no else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        official_accuracy = round(100 * (true_no + true_yes) / total, 1) if total else None
        official_precision = round(100 * precision, 1)
        official_recall = round(100 * recall, 1)
        precision_fraction = official_precision / 100
        recall_fraction = official_recall / 100
        official_f1 = round(
            2
            * precision_fraction
            * recall_fraction
            / (precision_fraction + recall_fraction + f1_epsilon)
            * 100,
            1,
        )
        return {
            "n": total,
            "correct": true_no + true_yes,
            "accuracy": round(100 * (true_no + true_yes) / total, 2) if total else None,
            "precision": round(100 * precision, 2),
            "recall": round(100 * recall, 2),
            "f1": round(100 * f1, 2),
            "official_cli": {
                "accuracy": official_accuracy,
                "precision": official_precision,
                "recall": official_recall,
                "f1": official_f1,
                "f1_epsilon": f1_epsilon,
            },
            "unknown_predictions": unknown_gold_no + unknown_gold_yes,
            "confusion_no_positive": {
                "tp_no": true_no,
                "tn_yes": true_yes,
                "fp_no": false_no,
                "fn_no": false_yes,
                "unknown_gold_no": unknown_gold_no,
                "unknown_gold_yes": unknown_gold_yes,
            },
        }

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row.get("category", "unknown"))].append(row)

    existence_categories = {"discriminative-hallucination"}
    attribute_categories = {
        "discriminative-attribute-state",
        "discriminative-attribute-number",
        "discriminative-attribute-action",
    }
    relation_categories = {
        "discriminative-relation",
        "relation",
    }

    def dimension(
        categories: set[str], f1_epsilon: float = 0.0001
    ) -> dict[str, Any]:
        return summarize(
            [row for row in rows if str(row.get("category", "unknown")) in categories],
            f1_epsilon,
        )

    return {
        "metric": "amber_discriminative_official",
        "positive_class": "no",
        "task": "complete discriminative task (d)",
        **summarize(rows),
        "by_dimension": {
            "existence": dimension(existence_categories, 0.001),
            "attribute": dimension(attribute_categories),
            "relation": dimension(relation_categories),
        },
        "by_category": {
            category: summarize(
                items, 0.001 if category == "discriminative-hallucination" else 0.0001
            )
            for category, items in sorted(by_category.items())
        },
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


def mmevalpro_official_score(scored_rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Reproduce MMEvalPro's released source/macro/micro aggregate statistics."""
    rows = [row for row in scored_rows if row.get("correct") is not None]

    def summarize(items: list[dict[str, Any]]) -> dict[str, float | None]:
        if not items:
            return {
                "genuine_accuracy_score": None,
                "average_score": None,
                "origin_score": None,
                "perception_score": None,
                "knowledge_score": None,
            }
        triplets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            triplets[str(item.get("metadata", {}).get("triplet_id"))].append(item)
        genuine = sum(all(bool(entry["correct"]) for entry in group) for group in triplets.values()) / len(triplets)

        def subset_score(name: str) -> float | None:
            subset = [item for item in items if item.get("metadata", {}).get("eval_type") == name]
            return sum(bool(item["correct"]) for item in subset) / len(subset) if subset else None

        return {
            "genuine_accuracy_score": round(genuine * 100, 2),
            "average_score": round(sum(bool(item["correct"]) for item in items) / len(items) * 100, 2),
            "origin_score": None if subset_score("Origin") is None else round(subset_score("Origin") * 100, 2),
            "perception_score": None if subset_score("Perception") is None else round(subset_score("Perception") * 100, 2),
            "knowledge_score": None if subset_score("Knowledge") is None else round(subset_score("Knowledge") * 100, 2),
        }

    sources = ["MMMU", "MathVista", "ScienceQA"]
    result = {source: summarize([row for row in rows if row.get("metadata", {}).get("source") == source]) for source in sources}
    result["Macro_Average"] = {
        metric: round(sum(result[source][metric] for source in sources if result[source][metric] is not None) /
                      sum(result[source][metric] is not None for source in sources), 2)
        if any(result[source][metric] is not None for source in sources) else None
        for metric in result[sources[0]]
    }
    result["Micro_Average"] = summarize(rows)
    return result
