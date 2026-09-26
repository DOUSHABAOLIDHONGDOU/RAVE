#!/usr/bin/env python3
"""Merge Pixel-Reasoner shards and apply each registered dataset's scorer."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.public_eval_support import (
    amber_discriminative_official_score,
    hallusionbench_official_style_score,
    mme_official_score,
    mmevalpro_official_score,
    yes_no_binary_score,
    write_scored_artifacts,
)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array: {path}")
    return rows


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
        "score": sum(components.values()),
        "max_score": 1_000,
        "components": components,
        "by_category": by_category,
    }


def official_aggregate(dataset: str, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if dataset == "mmevalpro":
        return mmevalpro_official_score(rows)
    if dataset == "ocrbench":
        return ocrbench_score(rows)
    if dataset == "hallusionbench":
        return hallusionbench_official_style_score(rows)
    if dataset in {"mme", "mme_hall"}:
        return mme_official_score(rows)
    if dataset == "amber":
        return amber_discriminative_official_score(rows)
    if dataset == "pope":
        return yes_no_binary_score(rows)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    expected = load_manifest(args.manifest.resolve())
    output_dir = args.output_dir.resolve()
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for index, row in enumerate(expected):
        question_id = str(row.get("question_id", row.get("id", "")))
        path = output_dir / "records" / f"{question_id}.json"
        if not path.is_file():
            missing.append(question_id)
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        record.setdefault("manifest_index", index)
        records.append(record)
    records.sort(key=lambda record: record["manifest_index"])
    atomic_jsonl(output_dir / "results.jsonl", records)

    report = write_scored_artifacts(
        expected,
        records,
        lambda record: record.get("final_response", ""),
        output_dir / "scored_results.json",
    )
    scored_rows = load_manifest(output_dir / "scored_results.json")
    methods = sorted({str(record.get("method", "unknown")) for record in records})
    metrics: dict[str, Any] = {
        "dataset": args.dataset,
        "model": "Pixel-Reasoner-7B",
        "method": methods[0] if len(methods) == 1 else methods,
        **report,
        "missing_ids": missing,
        "technical_failures": sum(
            record.get("status") == "technical_failure" for record in records
        ),
        "unparsed": sum(not record.get("answer_parse_valid") for record in records),
        "tool_calls": {
            str(count): sum(
                record.get("successful_visual_tool_calls") == count for record in records
            )
            for count in range(5)
        },
        "by_category": grouped(scored_rows, lambda row: row.get("category", "unknown")),
    }
    aggregate = official_aggregate(args.dataset, scored_rows)
    if aggregate is not None:
        metrics["official_aggregate"] = aggregate
        atomic_json(output_dir / f"{args.dataset}_official_score.json", aggregate)
    if args.dataset == "cvbench":
        metrics["by_split"] = grouped(
            scored_rows, lambda row: row.get("metadata", {}).get("split", "unknown")
        )
        metrics["by_task"] = grouped(
            scored_rows, lambda row: row.get("metadata", {}).get("task", "unknown")
        )
    if args.dataset == "mathvista":
        metrics["evaluation_protocol"] = (
            "Official MathVista testmini normalization applied to the model's boxed "
            "final answer; no external answer-extraction judge."
        )
        for field in ("question_type", "answer_type", "source", "task", "context", "grade"):
            metrics[f"by_{field}"] = grouped(
                scored_rows,
                lambda row, key=field: row.get("metadata", {}).get(key, "unknown"),
            )
    if args.dataset == "pope":
        metrics["by_split"] = grouped(
            scored_rows, lambda row: row.get("category", "unknown")
        )
        split_names = sorted(
            {str(row.get("category", "unknown")) for row in scored_rows}
        )
        metrics["by_split_binary"] = {
            name: yes_no_binary_score(
                [row for row in scored_rows if str(row.get("category", "unknown")) == name]
            )
            for name in split_names
        }
    if args.dataset == "crosshall":
        metrics["scope_warning"] = (
            "This is deterministic final-answer accuracy. Run the CrossHall judge pipeline "
            "on results.jsonl for trajectory-level CCP/CCI metrics."
        )
    atomic_json(output_dir / "metrics.json", metrics)
    atomic_json(
        output_dir / "completion.json",
        {
            "expected": len(expected),
            "completed": len(records),
            "missing": len(missing),
            "complete": len(records) == len(expected),
        },
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    if missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
