#!/usr/bin/env python3
"""Evaluate DeepEyesV2 with an explicit ``Final answer:`` output protocol.

The wrapper preserves the released DeepEyesV2 system prompt, reasoning loop,
Jupyter tools, and tool-returned observations.  Only the final-answer protocol
and generation guards differ from the released evaluator.
"""

from __future__ import annotations

import argparse
import copy
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


EVAL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_ROOT.parents[1]
DEEPEYES_ROOT = Path(
    os.environ.get("DEEPEYES_ROOT", PROJECT_ROOT / "third_party" / "DeepEyesV2")
)
KIT = DEEPEYES_ROOT / "evaluation" / "VLMEvalKit"
NEW_METHOD_ROOT = PROJECT_ROOT / "rave"
MAXIMUM_CHORD_METHOD_SERVER = NEW_METHOD_ROOT / "server.py"
MAXIMUM_CHORD_METHOD_DEFINITION = PROJECT_ROOT / "docs" / "algorithm.md"

# The official profile remains the default for every frozen endpoint.  The
# historical profile exists only to reproduce the archived 2026-08-16 public
# evaluation while tuning against its saved baseline.
OFFICIAL_MAX_TOKENS_PER_TURN = 20480
OFFICIAL_MAX_MODEL_LEN = 128000
OFFICIAL_MAX_PIXELS_PER_IMAGE = 12845056
OFFICIAL_MAX_TOOL_CALLS = 10
HISTORICAL_PUBLIC_MAX_TOKENS_PER_TURN = 2048
ANSWER_PROTOCOL = "final_answer_line_explicit_compatible_v5"
RELEASED_ANSWER_PROTOCOL = "released_answer_tags_v1"
FINAL_ANSWER_PROMPT = (
    "{question}\n\nReason step by step in <think> </think> tags. "
    "Use Python in <code> </code> tags to inspect the image when useful. "
    "After considering all evidence, finish with exactly one separate line "
    "'Final answer: <your concise final answer>'. For a yes/no question, "
    "write 'Final answer: Yes' only if the proposition asked in the question "
    "is supported by the visual evidence; otherwise write 'Final answer: No'. "
    "The final answer must agree with the visual reasoning."
)
FINAL_ANSWER_FALLBACK = (
    "Reason step by step and finish with exactly one separate line "
    "'Final answer: <your concise final answer>'. For a yes/no question, write "
    "Yes only if the proposition is supported by the visual evidence; otherwise write No."
)
CHAIR_FINAL_ANSWER_PROMPT = (
    "{question}\n\nInspect the complete image carefully and describe only visible content. "
    "Use Python in <code> </code> tags to inspect the image when useful. "
    "After considering all evidence, write one final line beginning exactly with the "
    "prefix 'Final answer: ' and continue immediately with your own detailed factual "
    "description of this specific image. Name the visible objects, people, actions, and "
    "setting without inventing uncertain details. Do not copy wording from these "
    "instructions, and do not answer only Yes or No."
)
CHAIR_FINAL_ANSWER_FALLBACK = (
    "Inspect the image carefully. Write one final line beginning exactly with "
    "'Final answer: ' and continue immediately with your own factual description of "
    "this specific image. Do not copy instruction wording or answer only Yes or No."
)
FINAL_ANSWER_REGEX = r"(?im)^[ \t]*Final answer:[ \t]*([^\r\n]+?)[ \t]*$"
RUNTIME_PROFILES = {
    "official": {
        "max_tokens": OFFICIAL_MAX_TOKENS_PER_TURN,
        "max_model_len": OFFICIAL_MAX_MODEL_LEN,
        "max_pixels": OFFICIAL_MAX_PIXELS_PER_IMAGE,
        "max_tool_calls": OFFICIAL_MAX_TOOL_CALLS,
    },
    "historical-public-20260816": {
        "max_tokens": HISTORICAL_PUBLIC_MAX_TOKENS_PER_TURN,
        "max_model_len": OFFICIAL_MAX_MODEL_LEN,
        "max_pixels": OFFICIAL_MAX_PIXELS_PER_IMAGE,
        "max_tool_calls": OFFICIAL_MAX_TOOL_CALLS,
    },
}
MANIFEST_ROOT = PROJECT_ROOT / "data" / "manifests"
MMSTAR_OFFICIAL_MANIFEST_ROOT = MANIFEST_ROOT
DEFAULT_VENV = Path(os.environ.get("RAVE_PYTHON_ENV", PROJECT_ROOT / ".venv"))
PUBLIC_EVAL_ROOT = MANIFEST_ROOT
PUBLIC_SUPPORT_ROOT = EVAL_ROOT
sys.path.insert(0, str(PUBLIC_SUPPORT_ROOT))
from public_eval_support import (
    mme_official_score,
    mmevalpro_official_score,
    normalize_yes_no,
    score_prediction,
    write_scored_artifacts,
)


class SampleTimeoutError(BaseException):
    """Raised when one adapter sample exceeds the configured wall-clock limit."""


class GenerationGuardError(RuntimeError):
    """Raised when a model turn violates a bounded-generation guard."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


SKIPPABLE_ERROR_PATTERNS = (
    "max_model_len",
    "maximum model length",
    "maximum context length",
    "longer than the maximum model length",
    "nonetype' object has no attribute 'replace'",
    "nonetype object has no attribute replace",
    "nonetype.replace",
)

DEFAULT_MANIFESTS = {
    "amber": MANIFEST_ROOT / "amber.json",
    "hrbench4k": MANIFEST_ROOT / "hrbench4k.json",
    "hrbench8k": MANIFEST_ROOT / "hrbench8k.json",
    "hallusionbench": MANIFEST_ROOT / "hallusionbench.json",
    "mmstar": MMSTAR_OFFICIAL_MANIFEST_ROOT / "mmstar.full.json",
    "pope": MANIFEST_ROOT / "pope.json",
    "mmhal_bench": MANIFEST_ROOT / "mmhal_bench.json",
    "chair": MANIFEST_ROOT / "chair.json",
    "vstar": MANIFEST_ROOT / "vstar.json",
    "crosshall": MANIFEST_ROOT / "crosshall.json",
    "ocrbench": PUBLIC_EVAL_ROOT / "ocrbench.json",
    "chartqa": PUBLIC_EVAL_ROOT / "chartqa.json",
    "realworldqa": PUBLIC_EVAL_ROOT / "realworldqa.json",
    "mme_realworld_lite": PUBLIC_EVAL_ROOT / "mme_realworld_lite.json",
    "zoombench": PUBLIC_EVAL_ROOT / "zoombench.json",
    "mmevalpro": PUBLIC_EVAL_ROOT / "mmevalpro.json",
    "cvbench": PUBLIC_EVAL_ROOT / "cvbench.json",
    "mme": PUBLIC_EVAL_ROOT / "mme.json",
    "mathvista": MANIFEST_ROOT / "mathvista.json",
}
REGISTERED_DATASETS = {
    "amber": "AMBER_Discriminative_Official",
    "hallusionbench": "CrossTurnHallusionBench450",
    "mmstar": "MMStar",
}
REGISTERED_DATASET_CONTRACTS = {}
DATASET_ALIASES = {
    "hr-bench-4k": "hrbench4k", "hr-bench-8k": "hrbench8k",
    "hallusion": "hallusionbench", "v*bench": "vstar", "vbench": "vstar",
    "crosshall-bench": "crosshall", "crosshallbench": "crosshall",
    "ocr-bench": "ocrbench", "chart-qa": "chartqa",
    "realworld-qa": "realworldqa", "mme-realworld-lite": "mme_realworld_lite",
    "mme_realworld": "mme_realworld_lite", "zoom-bench": "zoombench",
    "mmeval-pro": "mmevalpro", "cv-bench": "cvbench",
    "mme-benchmark": "mme",
    "math-vista": "mathvista",
    "mmhal": "mmhal_bench", "mmhal-bench": "mmhal_bench",
    "chair-bench": "chair",
}


def canonical_datasets(values: Iterable[str]) -> list[str]:
    selected: list[str] = []
    for value in values:
        key = DATASET_ALIASES.get(value.lower(), value.lower())
        if key == "all":
            selected.extend(DEFAULT_MANIFESTS)
        elif key in DEFAULT_MANIFESTS:
            selected.append(key)
        else:
            raise ValueError(f"Unknown dataset {value!r}; use --list-datasets.")
    return list(dict.fromkeys(selected))


def parse_overrides(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --manifest {value!r}; expected DATASET=/absolute/path.json")
        name, raw = value.split("=", 1)
        selected = canonical_datasets([name])
        if len(selected) != 1:
            raise ValueError("A manifest override must name one dataset, not 'all'.")
        result[selected[0]] = Path(raw).expanduser().resolve()
    return result



def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return rows


def resolve_manifest_image_path(path: Path, image_ref: str) -> Path:
    image_path = Path(image_ref).expanduser()
    if not image_path.is_absolute():
        return (path.parent / image_path).resolve()
    try:
        if image_path.is_file():
            return image_path
    except OSError:
        pass
    parts = image_path.parts
    for index in range(len(parts) - 1):
        if parts[index : index + 2] == ("data", "eval_inputs"):
            relocated = PROJECT_ROOT.joinpath(*parts[index:])
            try:
                if relocated.is_file():
                    return relocated
            except OSError:
                pass
            break
    return image_path


def canonical_rows(path: Path) -> list[dict[str, Any]]:
    """Normalize public test manifests to the released agent input schema."""
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(load_manifest(path)):
        item = dict(row)
        item["question_id"] = item.get("question_id", item.get("id"))
        item["text"] = item.get("text", item.get("question"))
        item["label"] = item.get("label", item.get("answer", item.get("gold")))
        item["manifest_index"] = item.get(
            "manifest_index", item.get("metadata", {}).get("manifest_index", index)
        )
        image_ref = item.get("image_path", item.get("image"))
        if image_ref:
            item["image_path"] = str(resolve_manifest_image_path(path, image_ref))
        if not item.get("question_id") or not item.get("text") or item.get("label") is None:
            raise ValueError(f"row {index} cannot be normalized to question_id/text/label")
        normalized.append(item)
    return normalized


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()




def manifest_semantic_sha256(path: Path) -> str:
    semantic_rows = [
        {
            "id": str(row["question_id"]),
            "text": row["text"],
            "label": row["label"],
            "category": row.get("category"),
        }
        for row in canonical_rows(path)
    ]
    payload = json.dumps(
        semantic_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def repeated_output(text: str) -> bool:
    """Detect long-line and terminal-block repetition without changing text."""
    lines = [line.strip() for line in text[-16384:].splitlines() if len(line.strip()) >= 32]
    common_line = Counter(lines).most_common(1)
    if common_line and common_line[0][1] >= 6:
        return True
    tail = text[-4096:]
    for width in range(16, min(256, len(tail) // 8) + 1):
        block = tail[-width:]
        if sum(character.isalpha() for character in block) >= 8 and tail.endswith(block * 8):
            return True
    return False


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(item.get("text", ""))
        for item in content
        if isinstance(item, dict) and item.get("type") == "text"
    )


def explicit_final_from_text(text: str) -> str:
    """Read one unambiguous explicit final, never reasoning or code text."""
    visible = re.sub(
        r"<think>.*?</think>|<code>.*?</code>", "", str(text), flags=re.DOTALL | re.IGNORECASE
    )
    if re.search(r"<(?:think|code)>", visible, re.IGNORECASE):
        return ""
    matches: list[tuple[int, str]] = []
    patterns = (
        FINAL_ANSWER_REGEX,
        r"<answer>\s*([^<\r\n]+?)\s*</answer>",
        r"\\+boxed\{\s*([^{}\r\n]+?)\s*\}",
    )
    for pattern in patterns:
        matches.extend(
            (match.start(), match.group(1).strip())
            for match in re.finditer(pattern, visible, re.IGNORECASE)
            if match.group(1).strip()
        )
    matches.sort(key=lambda item: item[0])
    canonical = {
        re.sub(r"\s+", " ", value).strip().rstrip(".").strip().casefold()
        for _, value in matches
    }
    return matches[0][1] if matches and len(canonical) == 1 else ""


def explicit_final_from_trace(trace: Any) -> str:
    """Read only the final assistant turn and reject missing/conflicting finals."""
    if not isinstance(trace, list):
        return ""
    assistant_turns = [
        message_text(message)
        for message in trace
        if isinstance(message, dict) and message.get("role") == "assistant"
    ]
    return explicit_final_from_text(assistant_turns[-1]) if assistant_turns else ""


def first_complete_final(text: str) -> str | None:
    """Return the prefix ending at the first complete, newline-terminated final."""
    pattern = r"(?im)^[ \t]*Final answer:[ \t]*[^\r\n]+?[ \t]*(?:</[\w-]+>[ \t]*)?\r?\n"
    # A transport chunk can contain more than one line. Do not hide a conflict
    # merely because the first final appears earlier in that same chunk.
    if not explicit_final_from_text(text):
        return None
    for match in re.finditer(pattern, text):
        prefix = text[: match.end()]
        if explicit_final_from_text(prefix):
            return prefix
    return None


def write_answer_protocol_config(output_dir: Path, args: argparse.Namespace) -> None:
    if args.answer_protocol == "released":
        payload = {
            "schema_version": 1,
            "answer_protocol": RELEASED_ANSWER_PROTOCOL,
            "answer_prefix": "<answer>",
            "answer_suffix": "</answer>",
            "parser": "released_VLLMAPI_agent_parser",
            "system_prompt": "released_unchanged",
            "reasoning_and_tool_trajectory": "released_unchanged",
        }
    else:
        payload = {
            "schema_version": 1,
            "answer_protocol": ANSWER_PROTOCOL,
            "answer_prefix": "Final answer:",
            "binary_semantics": "yes_if_visually_supported_else_no_when_the_task_is_binary",
            "accepted_explicit_forms": [
                "Final answer: <concise answer>",
                "<answer><concise answer></answer>",
                "\\boxed{<concise answer>}",
            ],
            "strict_final_only_parser": True,
            "conflicting_finals_are_invalid": True,
            "stop_after_first_complete_final": True,
            "require_explicit_final": args.require_explicit_final,
            "missing_final_recovery": (
                "model_forced_yes_no_choice_on_same_unredacted_context"
                if args.require_explicit_final
                else "disabled"
            ),
            "round_timeout_seconds": args.round_timeout_seconds,
            "stream_idle_timeout_seconds": args.stream_idle_timeout_seconds,
            "sample_timeout_seconds": args.sample_timeout_seconds,
            "repetition_guard": True,
            "system_prompt": "released_unchanged",
            "reasoning_and_tool_trajectory": "released_unchanged",
        }
    (output_dir / "answer_protocol.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


















def write_our_method_run_config(
    output_dir: Path, args: argparse.Namespace, manifests: dict[str, Path]
) -> None:
    """Snapshot the unified maximum-chord method and released agent contract."""
    official_agent_dir = args.deepeyes_kit / "vlmeval" / "api"
    tracked = {
        "runner": Path(__file__).resolve(),
        "method_server": MAXIMUM_CHORD_METHOD_SERVER.resolve(),
        "method_definition": MAXIMUM_CHORD_METHOD_DEFINITION.resolve(),
        "official_vllm_agent": (official_agent_dir / "vllm_api.py").resolve(),
        "official_agent_prompt": (official_agent_dir / "prompt.py").resolve(),
        "official_agent_utils": (official_agent_dir / "agent_utils.py").resolve(),
    }
    snapshot = {
        "schema_version": 1,
        "method_name": "rave_greedy_fps_attention",
        "method_version": 1,
        "evaluation_stage": args.method_evaluation_stage,
        "resolved_method": args.method,
        "resolved_mode": args.mode,
        "model": str(args.model.resolve()),
        "manifests": {
            name: {
                "path": str(path.resolve()),
                "sha256": sha256_file(path.resolve()),
                "semantic_sha256_without_image_paths": manifest_semantic_sha256(path.resolve()),
            }
            for name, path in manifests.items()
        },
        "effective_configuration": {
            "runtime_profile": args.runtime_profile,
            "attention_layer_one_indexed": args.method_attention_layer,
            "controlled_tokens_per_visual_return": args.method_controlled_tokens,
            "trigger": "every_visual_tool_return",
            "donor": "latest_crop_visual_tokens",
            "recipients": "original_image_and_previous_crops",
            "attention_stage": "post_softmax_pre_value",
            "recovery_fraction": 1.0,
            "max_model_len": args.method_max_model_len,
            "max_pixels_per_image": args.method_max_pixels,
            "model_dtype": args.method_dtype,
            "agent_temperature": args.temperature,
            "max_tool_calls": args.max_tool_calls,
            "max_tokens_per_turn": args.max_tokens,
            "answer_protocol": (
                RELEASED_ANSWER_PROTOCOL if args.answer_protocol == "released" else ANSWER_PROTOCOL
            ),
            "require_explicit_final": args.require_explicit_final,
            "round_timeout_seconds": args.round_timeout_seconds,
            "stream_idle_timeout_seconds": args.stream_idle_timeout_seconds,
            "sample_timeout_seconds": args.sample_timeout_seconds,
            "sandbox_url": args.sandbox_url,
            "sandbox_image_transport": "base64",
        },
        "runtime": {
            "argv": sys.argv,
            "python": str(args.python),
            "gpu_id": args.method_gpu_id,
            "api_base": args.api_base,
            "run_name": args.run_name,
            "output_dir": str(output_dir),
        },
        "tracked_files": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in tracked.items()
        },
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def validate_manifest(name: str, path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"[{name}] manifest is missing: {path}")
    rows = canonical_rows(path)
    missing = 0
    for index, row in enumerate(rows):
        required = {"question_id", "text", "label", "image_path"}
        absent = required - set(row)
        if absent:
            raise ValueError(f"[{name}] row {index} misses {sorted(absent)}")
        if not Path(row["image_path"]).is_file():
            missing += 1
    return len(rows), missing


def normalize(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    if text in {"yes", "no", "a", "b", "c", "d", "e", "f"}:
        return text
    boxed = re.search(r"\\boxed\s*\{\s*([a-f]|yes|no)\s*\}", text)
    if boxed:
        return boxed.group(1)
    option = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?\s*([a-f])\b", text)
    if option:
        return option.group(1)
    yn = re.search(r"\b(yes|no)\b", text)
    if yn:
        return yn.group(1)
    choice = re.search(r"(?:^|[^a-z])([a-f])(?:[^a-z]|$)", text)
    return choice.group(1) if choice else text


def pope_binary_metrics(answers: list[Any], predictions: list[Any]) -> dict[str, Any]:
    """Return the metrics reported by POPE plus the full binary confusion."""
    gold = [normalize(value) for value in answers]
    pred = [normalize(value) for value in predictions]
    tp = sum(answer == "yes" and prediction == "yes" for answer, prediction in zip(gold, pred))
    tn = sum(answer == "no" and prediction == "no" for answer, prediction in zip(gold, pred))
    fp = sum(answer == "no" and prediction == "yes" for answer, prediction in zip(gold, pred))
    fn = sum(answer == "yes" and prediction == "no" for answer, prediction in zip(gold, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(gold),
        "accuracy": (tp + tn) / len(gold) if gold else 0.0,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "yes_prediction_ratio": sum(value == "yes" for value in pred) / len(pred) if pred else 0.0,
        "unknown_predictions": sum(value not in {"yes", "no"} for value in pred),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def load_existing(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@contextlib.contextmanager
def sample_timeout(seconds: int | None, sample_id: str):
    if not seconds or seconds <= 0:
        yield
        return

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0)

    def raise_timeout(_signum: int, _frame: Any) -> None:
        raise SampleTimeoutError(f"{sample_id} exceeded {seconds}s")

    signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])


def skippable_error_reason(exc: BaseException) -> str | None:
    if isinstance(exc, SampleTimeoutError):
        return "sample_timeout"
    message = f"{type(exc).__name__}: {exc}".lower()
    for pattern in SKIPPABLE_ERROR_PATTERNS:
        if pattern in message:
            return "skippable_runtime_error"
    return None


def skipped_record(row: dict[str, Any], reason: str, exc: BaseException) -> dict[str, Any]:
    return {
        "id": str(row["question_id"]),
        "manifest_index": row.get("manifest_index"),
        "category": row.get("category"),
        "metadata": row.get("metadata", {}),
        "scoring": row.get("scoring", {}),
        "gold": row["label"],
        "prediction": "",
        "normalized_prediction": "",
        "correct": False,
        "answer_protocol": ANSWER_PROTOCOL,
        "answer_parse_valid": False,
        "generation_stop_reason": reason,
        "agent_trace": [],
        "visual_observations": [],
        "skipped": True,
        "skip_reason": reason,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def write_metrics(
    rows: list[dict[str, Any]], expected: int, path: Path, manifest_rows: list[dict[str, Any]] | None = None
) -> None:
    completed = {str(row["id"]): row for row in rows}
    if manifest_rows and any("scoring" in row for row in manifest_rows):
        scored_path = path.parent / "scored_results.json"
        report = write_scored_artifacts(
            manifest_rows,
            completed.values(),
            lambda record: record.get("prediction", ""),
            scored_path,
        )
        report.update({
            "metric": "source_dataset_policy_score",
            "skipped": sum(bool(row.get("skipped")) for row in completed.values()),
            "prediction_distribution": dict(
                sorted(Counter(str(row.get("normalized_prediction", "")) for row in completed.values()).items())
            ),
        })
        if any(row.get("metadata", {}).get("source") in {"MMMU", "MathVista", "ScienceQA"} for row in manifest_rows):
            scored_rows = json.loads(scored_path.read_text(encoding="utf-8"))
            (path.parent / "mmevalpro_official_score.json").write_text(
                json.dumps(mmevalpro_official_score(scored_rows), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if any(row.get("metadata", {}).get("source_dataset") == "MME" for row in manifest_rows):
            scored_rows = json.loads(scored_path.read_text(encoding="utf-8"))
            (path.parent / "mme_official_score.json").write_text(
                json.dumps(mme_official_score(scored_rows), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    report = {
        "total": expected,
        "completed": len(completed),
        "correct": sum(bool(row.get("correct")) for row in completed.values()),
        "accuracy": sum(bool(row.get("correct")) for row in completed.values()) / expected if expected else 0.0,
        "missing": expected - len(completed),
        "skipped": sum(bool(row.get("skipped")) for row in completed.values()),
        "prediction_distribution": dict(sorted(Counter(str(row.get("normalized_prediction", "")) for row in completed.values()).items())),
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def write_official_spreadsheet_metrics(dataset_dir: Path, registered_name: str, expected: int) -> tuple[int, int]:
    """Extract metrics and require VLMEvalKit's native POPE evaluation artifact."""
    candidates = list(dataset_dir.rglob(f"*_{registered_name}.xlsx"))
    if not candidates:
        raise FileNotFoundError(f"No released prediction spreadsheet for {registered_name} under {dataset_dir}")
    spreadsheet = max(candidates, key=lambda path: path.stat().st_mtime)
    import pandas as pd

    table = pd.read_excel(spreadsheet)
    required = {"answer", "prediction"}
    absent = required - set(table.columns)
    if absent:
        raise ValueError(f"{spreadsheet} misses {sorted(absent)}")
    completed = len(table)
    correct = sum(normalize(prediction) == normalize(answer) for answer, prediction in zip(table["answer"], table["prediction"]))
    report = {
        "metric": "exact_match_on_released_prediction",
        "prediction_file": str(spreadsheet),
        "total": expected,
        "completed": completed,
        "correct": correct,
        "accuracy": correct / expected if expected else 0.0,
        "missing": expected - completed,
    }
    if "POPE" in registered_name.upper():
        report["pope_official_metrics"] = pope_binary_metrics(
            table["answer"].tolist(), table["prediction"].tolist()
        )
        if "category" in table.columns:
            report["pope_metrics_by_category"] = {
                str(category): pope_binary_metrics(group["answer"].tolist(), group["prediction"].tolist())
                for category, group in table.groupby("category", dropna=False)
            }
        score_candidates = list(dataset_dir.rglob(f"*_{registered_name}_score.csv"))
        if not score_candidates:
            raise ValueError(
                f"VLMEvalKit did not produce its native POPE score CSV for {registered_name} under {dataset_dir}"
            )
        score_file = max(score_candidates, key=lambda candidate: candidate.stat().st_mtime)
        official_score = pd.read_csv(score_file)
        report["vlmevalkit_score_file"] = str(score_file)
        report["vlmevalkit_pope_score"] = official_score.to_dict(orient="records")
    (dataset_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[metrics] {json.dumps(report, ensure_ascii=False)}", flush=True)
    return completed, correct


def validate_registered_dataset_contract(
    python: Path, kit: Path, dataset_slug: str, registered_name: str
) -> None:
    """Fail before inference if a local benchmark silently falls back to a custom adapter."""
    contract = REGISTERED_DATASET_CONTRACTS.get(dataset_slug)
    if contract is None:
        return

    probe = r'''
import json
from vlmeval.dataset import DATASET_TYPE, build_dataset

name = __import__("os").environ["DEEPEYES_CONTRACT_DATASET"]
dataset = build_dataset(name)
prompt = dataset.build_prompt(dataset.data.iloc[0])
prompt_text = "\n".join(
    str(item.get("value", "")) for item in prompt if item.get("type") == "text"
)
print("DEEPEYES_DATASET_CONTRACT=" + json.dumps({
    "class_name": type(dataset).__name__,
    "dataset_type": DATASET_TYPE(name),
    "rows": len(dataset),
    "prompt_text": prompt_text,
}, ensure_ascii=False))
'''
    env = os.environ | {"DEEPEYES_CONTRACT_DATASET": registered_name}
    result = subprocess.run(
        [str(python), "-c", probe],
        cwd=kit,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    marker = "DEEPEYES_DATASET_CONTRACT="
    payload_line = next((line for line in result.stdout.splitlines() if line.startswith(marker)), None)
    if result.returncode != 0 or payload_line is None:
        details = (result.stderr or result.stdout).strip()[-4000:]
        raise RuntimeError(f"[{dataset_slug}] cannot validate registered dataset contract: {details}")

    payload = json.loads(payload_line[len(marker):])
    failures = []
    if payload["class_name"] != contract["class_name"]:
        failures.append(f"class={payload['class_name']} (expected {contract['class_name']})")
    if payload["dataset_type"] != contract["dataset_type"]:
        failures.append(f"type={payload['dataset_type']} (expected {contract['dataset_type']})")
    required_text = contract["required_prompt_text"]
    if required_text not in payload["prompt_text"].lower():
        failures.append(f"prompt does not contain {required_text!r}")
    if payload["rows"] != contract["expected_rows"]:
        failures.append(f"rows={payload['rows']} (expected {contract['expected_rows']})")
    if failures:
        raise RuntimeError(
            f"[{dataset_slug}] registered dataset contract failed for {registered_name}: "
            + "; ".join(failures)
        )
    print(
        f"[{dataset_slug}] dataset contract: class={payload['class_name']} "
        f"type={payload['dataset_type']} rows={payload['rows']}",
        flush=True,
    )


def registered_expected_rows(dataset_slug: str, fallback_manifest: Path) -> int:
    """Use the registered dataset contract without requiring an adapter manifest."""
    contract = REGISTERED_DATASET_CONTRACTS.get(dataset_slug)
    if contract is not None and "expected_rows" in contract:
        return int(contract["expected_rows"])
    return len(canonical_rows(fallback_manifest))


def agent_question_text(dataset_slug: str, text: Any) -> str:
    """Match registered prompts exactly; retain the legacy wrapper elsewhere."""
    question_text = str(text)
    # The released 2026-08-16 ChartQA run passed the manifest question through
    # verbatim. Adding the legacy ``Question:`` wrapper changes otherwise
    # identical agent trajectories and invalidates comparisons with its frozen
    # 2192/2500 baseline.
    if (
        dataset_slug in REGISTERED_DATASETS
        or dataset_slug == "chartqa"
        or question_text.lstrip().startswith("Question:")
    ):
        return question_text
    return f"Question: {question_text}"


def wait_for_server(port: int, process: subprocess.Popen[str], log_path: Path) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    # Cold reads of the seven-shard checkpoint can exceed 15 minutes on the
    # shared data volume. This changes startup tolerance only, not inference.
    for _ in range(360):
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except Exception:
            if process.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                raise RuntimeError(f"DeepEyesV2 vLLM exited early. Last log lines:\n{tail}")
            time.sleep(5)
    raise TimeoutError(f"DeepEyesV2 vLLM did not become ready at {url}")


def run_manifest_agent(args: argparse.Namespace, name: str, manifest: Path, output_dir: Path) -> None:
    """Run the released agent with the selected, explicitly recorded answer protocol."""
    rows = canonical_rows(manifest)
    output = output_dir / "results.jsonl"
    metrics = output_dir / "metrics.json"
    trace_dir = output_dir / "tool_observations"
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    existing = load_existing(output) if args.resume else []
    expected_answer_protocol = (
        RELEASED_ANSWER_PROTOCOL if args.answer_protocol == "released" else ANSWER_PROTOCOL
    )
    if existing and any(row.get("answer_protocol") != expected_answer_protocol for row in existing):
        raise ValueError(
            f"{output} contains results from another answer protocol; "
            "use a new output directory instead of mixing runs"
        )
    completed = {str(row["id"]) for row in existing}
    pending = [row for row in rows if str(row["question_id"]) not in completed]
    if args.limit is not None:
        pending = pending[:args.limit]

    os.environ["CODE_SERVER_BASE"] = args.sandbox_url
    # The source-test images are local host files, not Docker-mounted paths. Use
    # the base64 initialization transport shipped by DeepEyesV2's inference demo.
    os.environ["DEEPEYES_SANDBOX_IMAGE_TRANSPORT"] = "base64"
    os.environ["DEEPEYES_AGENT_TRACE_DIR"] = str(trace_dir.resolve())
    os.environ["DEEPEYES_STOP_ON_DETERMINISTIC_NO_ACTION"] = "1"
    os.environ.setdefault("DEEPEYES_ORIGIN_PATH", str((PROJECT_ROOT / "official_sources" / "eval_data" / "images").resolve()))
    os.environ.setdefault("DEEPEYES_RESIZE_PATH", str((output_dir / "resized_images").resolve()))
    sys.path.insert(0, str(args.deepeyes_kit.resolve()))
    from vlmeval.api import vllm_api as deep_vllm_api

    if not hasattr(deep_vllm_api, "_released_agent_config_snapshot"):
        deep_vllm_api._released_agent_config_snapshot = copy.deepcopy(
            deep_vllm_api.AGENT_CONFIG
        )
    deep_vllm_api.AGENT_CONFIG.clear()
    deep_vllm_api.AGENT_CONFIG.update(
        copy.deepcopy(deep_vllm_api._released_agent_config_snapshot)
    )
    if args.answer_protocol == "final-line":
        # Keep the released system prompt and agent loop. Only replace the final
        # output contract that is known to trigger a strong Yes prior at <answer>.
        deep_vllm_api.AGENT_CONFIG.update(
            {
                "user_template": (
                    CHAIR_FINAL_ANSWER_PROMPT if name == "chair" else FINAL_ANSWER_PROMPT
                ),
                "fallback_text": (
                    CHAIR_FINAL_ANSWER_FALLBACK if name == "chair" else FINAL_ANSWER_FALLBACK
                ),
                "answer_regex": FINAL_ANSWER_REGEX,
                "answer_prefix": "Final answer:",
                "answer_suffix": "",
            }
        )

    class FinalAnswerVLLMAPI(deep_vllm_api.VLLMAPI):
        """Stream vLLM turns so a complete final line can cancel generation."""

        def __init__(self, *agent_args: Any, stream_final: bool, **agent_kwargs: Any) -> None:
            self.stream_final = stream_final
            self.round_timeout_seconds = args.round_timeout_seconds
            self.stream_idle_timeout_seconds = args.stream_idle_timeout_seconds
            self.last_stop_reason: str | None = None
            self.last_format_repair: dict[str, Any] | None = None
            self.agent_request_count = 0
            super().__init__(*agent_args, **agent_kwargs)

        def request_with_retry(self, headers: Any, payload: dict[str, Any]) -> Any:
            if not self.stream_final:
                self.last_stop_reason = None
                self.agent_request_count += 1
                result = super().request_with_retry(headers, payload)
                raw = result[1].get("raw_response", "") if isinstance(result[1], dict) else ""
                if explicit_final_from_text(raw):
                    self.last_stop_reason = "server_final_answer"
                elif (
                    args.require_explicit_final
                    and args.answer_protocol == "final-line"
                    and (
                        "<code>" not in str(raw).lower()
                        or "final answer:" in str(raw).lower()
                        or "<final_answer>" in str(raw).lower()
                        or "\\boxed" in str(raw)
                        or self.agent_request_count >= args.max_tool_calls + 1
                    )
                ):
                    binary_repair = name == "pope"
                    repair_prompt = (
                        "Your preceding response did not submit an explicit final answer. "
                        "Using the question, visual evidence, tool observations, and reasoning "
                        "already present in this conversation, choose the correct answer now. "
                        + (
                            "Respond with exactly one token: Yes or No. Do not add reasoning, tags, "
                            "code, punctuation, or any other text."
                            if binary_repair
                            else (
                                "Respond with exactly one line beginning 'Final answer: ' and "
                                "continue immediately with your own detailed factual description "
                                "of this specific image. Do not copy instruction wording, answer "
                                "only Yes or No, or add reasoning, tags, or code."
                                if name == "chair"
                                else "Respond with exactly one line in the form 'Final answer: "
                                "<your concise answer>'. Do not add reasoning, tags, code, or any other text."
                            )
                        )
                    )
                    repair_payload = copy.deepcopy(payload)
                    repair_payload["messages"] = list(repair_payload.get("messages") or []) + [
                        {"role": "assistant", "content": str(raw)},
                        {"role": "user", "content": repair_prompt},
                    ]
                    repair_payload.update({"max_tokens": 1 if binary_repair else 256, "temperature": 0.0})
                    if binary_repair:
                        repair_payload["forced_choices"] = ["Yes", "No"]
                    repair_result = super().request_with_retry(headers, repair_payload)
                    repair_body = repair_result[1]
                    repair_raw = (
                        repair_body.get("raw_response", "")
                        if isinstance(repair_body, dict)
                        else repair_body
                    )
                    if binary_repair:
                        repaired_answer = normalize_yes_no(str(repair_raw))
                        if repaired_answer not in {"yes", "no"}:
                            raise GenerationGuardError("forced_finalization_unparsed")
                        final_response = f"Final answer: {repaired_answer.title()}"
                    else:
                        repaired_answer = explicit_final_from_text(str(repair_raw))
                        if not repaired_answer:
                            plain_answer = str(repair_raw).strip()
                            if not plain_answer or "\n" in plain_answer or re.search(
                                r"<(?:think|code)>", plain_answer, re.IGNORECASE
                            ):
                                raise GenerationGuardError("open_finalization_unparsed")
                            repaired_answer = plain_answer
                        final_response = f"Final answer: {repaired_answer}"
                    body = dict(repair_body) if isinstance(repair_body, dict) else {}
                    body.update({"response": final_response, "raw_response": final_response})
                    self.last_format_repair = {
                        "used": True,
                        "draft_response": str(raw),
                        "repair_prompt": repair_prompt,
                        "model_forced_choices": ["Yes", "No"] if binary_repair else None,
                        "model_choice": repaired_answer,
                        "serialized_final": final_response,
                    }
                    self.last_stop_reason = "model_forced_explicit_final"
                    return repair_result[0], body, repair_result[2]
                return result

            import requests

            request_payload = dict(payload)
            request_payload.update({"stream": True, "stream_options": {"include_usage": True}})
            response = requests.post(
                self._next_api_base(),
                headers=headers,
                data=json.dumps(request_payload),
                stream=True,
                timeout=(10, self.stream_idle_timeout_seconds),
            )
            response.raise_for_status()
            started = time.monotonic()
            text = ""
            checked_length = 0
            finish_reason: str | None = None
            self.last_stop_reason = None
            try:
                for line in response.iter_lines(decode_unicode=True):
                    if time.monotonic() - started >= self.round_timeout_seconds:
                        self.last_stop_reason = "round_timeout"
                        raise GenerationGuardError("round_timeout")
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    text += choice.get("delta", {}).get("content") or ""
                    finish_reason = choice.get("finish_reason") or finish_reason
                    complete = first_complete_final(text)
                    if complete is not None:
                        text = complete
                        self.last_stop_reason = "client_final_answer"
                        break
                    if len(text) - checked_length >= 256:
                        checked_length = len(text)
                        if repeated_output(text):
                            self.last_stop_reason = "repetition_abort"
                            raise GenerationGuardError("repetition_abort")
                if finish_reason == "length":
                    self.last_stop_reason = "generation_limit"
                    raise GenerationGuardError("generation_limit")
                if self.last_stop_reason is None:
                    self.last_stop_reason = finish_reason or "stream_complete"
            finally:
                response.close()

            answer = text.strip()
            result = {"response": explicit_final_from_text(answer) or answer, "raw_response": answer}
            return 0, result, response

    api_base = args.api_base.rstrip("/")
    if api_base.endswith("/v1"):
        api_base = api_base[:-3]

    def new_agent() -> Any:
        instance = FinalAnswerVLLMAPI(
            model=args.served_model,
            api_base=api_base,
            agent_try=args.max_tool_calls,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.round_timeout_seconds,
            retry=1,
            wait=0,
            verbose=True,
            agent_trace_dir=str(trace_dir.resolve()),
            stream_final=(
                args.method == "baseline"
                and args.answer_protocol == "final-line"
                and not args.baseline_nonstream_endpoint
            ),
        )
        instance.set_inference_mode("agent")
        return instance

    verifier = None
    if args.method == "evidence-verifier":
        sys.path.insert(0, str(METHOD_ROOT.resolve()))
        from visual_evidence_verifier import VisualEvidenceVerifier

        verifier = VisualEvidenceVerifier(
            args.model, gpu=args.method_verifier_gpu_id, max_pixels=args.method_max_pixels
        )

    agent = new_agent()
    written = list(existing)
    mode = "a" if args.resume and output.exists() else "w"
    with output.open(mode, encoding="utf-8") as handle:
        for position, row in enumerate(pending, start=1):
            sample_id = str(row["question_id"])
            started = time.monotonic()
            try:
                agent.last_stop_reason = None
                agent.last_format_repair = None
                agent.agent_request_count = 0
                question_text = agent_question_text(name, row["text"])
                with sample_timeout(args.sample_timeout_seconds, sample_id):
                    result = agent.generate([
                        {"type": "image", "value": str(Path(row["image_path"]).resolve())},
                        {"type": "text", "value": question_text},
                    ])
                agent_prediction = result.get("response", "") if isinstance(result, dict) else result
                trace = result.get("raw_response", []) if isinstance(result, dict) else []
                prediction = (
                    str(agent_prediction).strip()
                    if args.answer_protocol == "released"
                    else explicit_final_from_trace(trace)
                )
                if (
                    args.answer_protocol == "final-line"
                    and not prediction
                    and agent.last_stop_reason == "server_final_answer"
                    and str(agent_prediction).strip()
                ):
                    # The endpoint only emits this stop reason after validating
                    # an explicit final line. Preserve that extracted value if
                    # the serialized trace is not yet visible to the parser.
                    prediction = str(agent_prediction).strip()
                if normalize(row["label"]) in {"yes", "no"}:
                    # The released agent has already isolated the content of
                    # the final <answer> tag. HallusionBench asks for a
                    # one-sentence Yes/No answer, so score that extracted
                    # content with the shared official-style normalizer rather
                    # than rejecting valid answers such as "Yes, they are.".
                    prediction = normalize_yes_no(prediction)
                answer_parse_valid = bool(prediction)
                verification: dict[str, Any] | None = None
                decision_source = "agent"
                if verifier is not None:
                    from visual_evidence_verifier import last_visual_observation

                    observation = last_visual_observation(trace)
                    if observation is None:
                        decision_source = "agent_no_visual_tool_return"
                    else:
                        try:
                            verification = verifier.verify(str(row["text"]), observation)
                            if verification["prediction"] in {"yes", "no"}:
                                prediction = verification["prediction"]
                                decision_source = "visual_evidence_verifier"
                            else:
                                decision_source = "agent_verifier_unparsed"
                        except Exception as verifier_exc:
                            verification = {"error": f"{type(verifier_exc).__name__}: {verifier_exc}",
                                            "image_path": str(observation)}
                            decision_source = "agent_verifier_error"
                assessment = score_prediction(row, prediction) if "scoring" in row else None
                record = {
                    "id": sample_id, "gold": row["label"], "prediction": prediction,
                    "manifest_index": row.get("manifest_index"),
                    "category": row.get("category"),
                    "metadata": row.get("metadata", {}),
                    "scoring": row.get("scoring", {}),
                    "normalized_prediction": assessment["normalized_prediction"] if assessment else normalize(prediction),
                    "correct": bool(answer_parse_valid) and (
                        assessment["correct"] if assessment else normalize(prediction) == normalize(row["label"])
                    ),
                    "answer_protocol": expected_answer_protocol,
                    "answer_parse_valid": answer_parse_valid,
                    "agent_extracted_response": agent_prediction,
                    "generation_stop_reason": agent.last_stop_reason,
                    "agent_trace": trace,
                    "visual_observations": result.get("image_path_list", []) if isinstance(result, dict) else [],
                }
                if args.require_explicit_final:
                    record["format_repair"] = agent.last_format_repair or {"used": False}
                if verifier is not None:
                    record.update({
                        "agent_prediction": agent_prediction,
                        "decision_source": decision_source,
                        "visual_verification": verification,
                    })
            except SampleTimeoutError as exc:
                record = skipped_record(row, "sample_timeout", exc)
                agent = new_agent()
            except Exception as exc:
                # Protocol runs keep the full manifest denominator: every
                # timeout/runtime failure is recorded and scored as incorrect.
                reason = skippable_error_reason(exc) or "runtime_error"
                record = skipped_record(row, reason, exc)
                agent = new_agent()
            record["answer_protocol"] = expected_answer_protocol
            record["elapsed_seconds"] = round(time.monotonic() - started, 3)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            written.append(record)
            if record.get("skipped"):
                print(f"[{name} {position}/{len(pending)}] {record['id']}: SKIPPED {record['skip_reason']}", flush=True)
            else:
                print(f"[{name} {position}/{len(pending)}] {record['id']}: {record['normalized_prediction']}", flush=True)
    write_metrics(written, len(rows), metrics, rows)


def main() -> None:
    default_python = DEFAULT_VENV / "bin" / "python"
    default_vllm = DEFAULT_VENV / "bin" / "vllm"
    try:
        has_default_python = default_python.is_file()
    except OSError:
        has_default_python = False
    try:
        has_default_vllm = default_vllm.is_file()
    except OSError:
        has_default_vllm = False
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", default=["all"], help="Dataset alias(es), or all.")
    parser.add_argument("--manifest", action="append", default=[], metavar="DATASET=PATH",
                        help="Override the source JSON manifest used by --mode adapter.")
    parser.add_argument("--mode", choices=["auto", "official", "adapter"], default="auto",
                        help="Final-answer experiments use the manifest agent for every dataset so the protocol is identical.")
    parser.add_argument(
        "--method",
        choices=["baseline", "ours"],
        default="baseline",
        help="baseline uses released vLLM; ours uses RAVE.",
    )
    parser.add_argument(
        "--method-evaluation-stage",
        choices=[
            "zero_shot_transfer",
            "development_parameter_search",
            "independent_validation",
            "final_heldout",
            "diagnostic",
        ],
        default="development_parameter_search",
        help="Audit label written for explicit non-preset method runs.",
    )
    parser.add_argument(
        "--method-attention-layer",
        type=int,
        choices=range(1, 29),
        default=14,
        help="One-indexed decoder layer for Our Method (development search: 1-28).",
    )
    parser.add_argument(
        "--method-controlled-tokens",
        type=int,
        default=32,
        help=(
            "Positive number of post-tool prediction steps controlled by RAVE; "
            "use the per-turn generation limit for the All-tokens setting."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Released agent decoding temperature; 0 selects deterministic greedy decoding.",
    )
    parser.add_argument(
        "--answer-protocol",
        choices=["final-line", "released"],
        default="final-line",
        help="Answer contract. HRBench runs matched to the released baseline use released.",
    )
    parser.add_argument("--method-gpu-id", default="0",
                        help="Physical GPU ID for the single-GPU Our Method endpoint.")
    parser.add_argument("--method-dtype", choices=["float16", "bfloat16"], default="float16",
                        help="Method endpoint dtype; float16 matches released DeepEyesV2 vLLM dtype=auto.")
    parser.add_argument("--method-max-model-len", type=int, default=OFFICIAL_MAX_MODEL_LEN)
    parser.add_argument("--method-max-pixels", type=int, default=OFFICIAL_MAX_PIXELS_PER_IMAGE,
                        help="Per-image visual-token budget for Our Method evaluation.")
    parser.add_argument(
        "--runtime-profile",
        choices=sorted(RUNTIME_PROFILES),
        default="official",
        help=(
            "Runtime budget contract. historical-public-20260816 reproduces the archived "
            "DeepEyesV2 public-source run with max_tokens=2048; frozen presets require official."
        ),
    )
    parser.add_argument("--list-datasets", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--start-server", action="store_true")
    parser.add_argument("--run-name", default=time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--deepeyes-kit", type=Path, default=KIT)
    parser.add_argument("--python", type=Path, default=default_python if has_default_python else Path(sys.executable))
    parser.add_argument("--vllm", type=Path, default=default_vllm if has_default_vllm else Path("vllm"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            os.environ.get(
                "DEEPEYES_MODEL", PROJECT_ROOT / "checkpoints" / "DeepEyesV2-7B"
            )
        ),
    )
    parser.add_argument("--served-model", default="DeepEyesV2-7B")
    parser.add_argument("--api-base", default="http://127.0.0.1:18000")
    parser.add_argument(
        "--baseline-nonstream-endpoint",
        action="store_true",
        help="Use a matched Transformers endpoint for baseline instead of vLLM streaming.",
    )
    parser.add_argument("--sandbox-url", default="http://127.0.0.1:18901/jupyter_sandbox")
    parser.add_argument("--gpu-ids", default="0,1,2,3")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=float(os.environ.get("DEEPEYES_VLLM_GPU_MEMORY_UTILIZATION", "0.75")))
    parser.add_argument("--vllm-max-model-len", type=int, default=int(os.environ.get("DEEPEYES_VLLM_MAX_MODEL_LEN", str(OFFICIAL_MAX_MODEL_LEN))))
    parser.add_argument("--vllm-max-num-seqs", type=int, default=int(os.environ.get("DEEPEYES_VLLM_MAX_NUM_SEQS", "4")))
    parser.add_argument("--vllm-max-images", type=int, default=int(os.environ.get("DEEPEYES_VLLM_MAX_IMAGES", "32")))
    parser.add_argument("--max-tool-calls", type=int, default=OFFICIAL_MAX_TOOL_CALLS, help="Released VLLMAPI agent_try limit.")
    parser.add_argument("--max-tokens", type=int, default=OFFICIAL_MAX_TOKENS_PER_TURN,
                        help="Per-turn generation budget; matches the released DeepEyesV2 eval configuration.")
    parser.add_argument("--sample-timeout-seconds", type=int, default=300,
                        help="Skip one adapter sample after this many seconds; use 0 to disable.")
    parser.add_argument("--round-timeout-seconds", type=int, default=120,
                        help="Stop a single model turn after this many seconds.")
    parser.add_argument("--stream-idle-timeout-seconds", type=int, default=30,
                        help="Stop a baseline streaming request after this many seconds without data.")
    parser.add_argument("--api-nproc", type=int, default=4)
    parser.add_argument("--max-dataset-attempts", type=int, default=3,
                        help="Retry a released registered dataset from VLMEvalKit progress files if incomplete.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--require-explicit-final",
        action="store_true",
        help=(
            "When a final-line run omits an explicit final, ask the same model once on the "
            "same unredacted context. POPE uses a constrained Yes/No choice; open-ended "
            "datasets retain an open-ended concise answer."
        ),
    )
    parser.add_argument("--limit", type=int, help="Limit adapter instances for a smoke test.")
    args = parser.parse_args()

    if args.round_timeout_seconds <= 0 or args.stream_idle_timeout_seconds <= 0:
        parser.error("round and stream-idle timeouts must be positive")
    if args.temperature < 0:
        parser.error("--temperature must be non-negative")
    if args.require_explicit_final and (
        args.answer_protocol != "final-line"
        or (args.method != "ours" and not args.baseline_nonstream_endpoint)
    ):
        parser.error(
            "--require-explicit-final requires --method ours, or a matched "
            "--baseline-nonstream-endpoint, with --answer-protocol final-line"
        )

    if args.list_datasets:
        for name, path in DEFAULT_MANIFESTS.items():
            mode = "registered" if name in REGISTERED_DATASETS else "agent-adapter"
            print(f"{name:15} {mode:13} {path}")
        return
    try:
        datasets = canonical_datasets(args.dataset)
        overrides = parse_overrides(args.manifest)
    except ValueError as exc:
        parser.error(str(exc))
    manifests = {name: overrides.get(name, DEFAULT_MANIFESTS[name]) for name in datasets}
    if not (args.deepeyes_kit / "vlmeval" / "api" / "vllm_api.py").is_file():
        parser.error(f"Not a DeepEyesV2 VLMEvalKit checkout: {args.deepeyes_kit}")
    runtime_profile = RUNTIME_PROFILES[args.runtime_profile]
    required_runtime = {
        "--max-tokens": (args.max_tokens, runtime_profile["max_tokens"]),
        "--vllm-max-model-len": (args.vllm_max_model_len, runtime_profile["max_model_len"]),
        "--method-max-model-len": (args.method_max_model_len, runtime_profile["max_model_len"]),
        "--method-max-pixels": (args.method_max_pixels, runtime_profile["max_pixels"]),
        "--max-tool-calls": (args.max_tool_calls, runtime_profile["max_tool_calls"]),
    }
    mismatches = [
        f"{flag}={actual} (required {required})"
        for flag, (actual, required) in required_runtime.items()
        if actual != required
    ]
    if mismatches:
        parser.error(
            f"DeepEyesV2 runtime profile {args.runtime_profile!r} mismatch: "
            + "; ".join(mismatches)
        )

    def use_registered(name: str) -> bool:
        del name
        # The released run.py child imports its own <answer> prompt. The
        # final-line experiment therefore uses one in-process released agent
        # for baseline and ours, including datasets registered by VLMEvalKit.
        return False

    if args.validate:
        failed = False
        for name, path in manifests.items():
            if use_registered(name):
                print(f"{name:15} mode=official-registered  dataset={REGISTERED_DATASETS[name]}")
                continue
            try:
                count, missing = validate_manifest(name, path)
                print(f"{name:15} mode=official-agent-adapter rows={count:<6} missing_images={missing:<6} manifest={path}")
                failed |= bool(missing)
            except Exception as exc:
                failed = True
                print(f"{name:15} INVALID: {exc}", file=sys.stderr)
        if failed:
            raise SystemExit(1)
        return
    if not args.run and not args.dry_run:
        parser.error("Choose --validate, --dry-run, --run, or --list-datasets.")
    if args.method == "baseline" and len(args.gpu_ids.split(",")) != 4:
        parser.error("DeepEyesV2's released deployment requires exactly four GPUs in --gpu-ids.")
    if args.method == "ours":
        if not MAXIMUM_CHORD_METHOD_SERVER.is_file():
            parser.error(f"Missing Our Method server: {MAXIMUM_CHORD_METHOD_SERVER}")
        if not MAXIMUM_CHORD_METHOD_DEFINITION.is_file():
            parser.error(f"Missing Our Method definition: {MAXIMUM_CHORD_METHOD_DEFINITION}")
    for name, path in manifests.items():
        if not use_registered(name):
            validate_manifest(name, path)

    output_dir = (args.output_dir or EVAL_ROOT / "results" / "deepeyesv2" / args.run_name).resolve()
    if args.run:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_answer_protocol_config(output_dir, args)
        if args.method == "ours":
            write_our_method_run_config(output_dir, args, manifests)
    os.environ.update({
        "VLMEVAL_DEEPEYESV2_MINIMAL_CONFIG": "1",
        "LMUData": str(PROJECT_ROOT / "official_sources" / "eval_data"),
        "DEEPEYES_ORIGIN_PATH": str(PROJECT_ROOT / "official_sources" / "eval_data" / "images"),
        "DEEPEYES_RESIZE_PATH": str(PROJECT_ROOT / "official_sources" / "eval_data" / "resized_images"),
        "CODE_SERVER_BASE": args.sandbox_url,
        "VLLM_USE_V1": "0",
        "VLLM_ATTENTION_BACKEND": "XFORMERS",
    })
    for name in datasets:
        if use_registered(name):
            validate_registered_dataset_contract(
                args.python, args.deepeyes_kit, name, REGISTERED_DATASETS[name]
            )
    server: subprocess.Popen[str] | None = None
    attention_methods = {"ours"}
    server_log = output_dir / ("method_server.log" if args.method in attention_methods else "vllm_server.log")
    try:
        if args.start_server:
            port = int(args.api_base.rstrip("/").split(":")[-1].split("/")[0])
            if args.method in attention_methods:
                command = [
                    str(args.python), str(MAXIMUM_CHORD_METHOD_SERVER), "--model", str(args.model),
                    "--attention-layer", str(args.method_attention_layer), "--host", "127.0.0.1",
                    "--port", str(port), "--served-model-name", args.served_model, "--gpu", "0",
                    "--dtype", args.method_dtype,
                    "--max-model-len", str(args.method_max_model_len),
                    "--max-pixels", str(args.method_max_pixels), "--event-log",
                    str(output_dir / "rave_events.jsonl"),
                    # Do not silently lower the released agent's per-turn
                    # generation budget when the attention method is enabled.
                    "--max-new-tokens", str(args.max_tokens),
                    "--controlled-tokens", str(args.method_controlled_tokens),
                    "--round-timeout-seconds", str(args.round_timeout_seconds),
                    "--answer-protocol", args.answer_protocol,
                ]
            else:
                command = [str(args.vllm), "serve", str(args.model), "--served-model-name", args.served_model,
                           "--host", "127.0.0.1", "--port", str(port), "--tensor-parallel-size", "4",
                           "--gpu-memory-utilization", str(args.vllm_gpu_memory_utilization),
                           "--max-model-len", str(args.vllm_max_model_len),
                           "--max-num-seqs", str(args.vllm_max_num_seqs),
                           "--limit-mm-per-prompt", f"image={args.vllm_max_images}", "--trust-remote-code"]
            if args.dry_run:
                visible_devices = args.method_gpu_id if args.method in attention_methods else args.gpu_ids
                print("CUDA_VISIBLE_DEVICES=" + visible_devices + " " + " ".join(command))
            else:
                with server_log.open("w", encoding="utf-8") as log:
                    visible_devices = args.method_gpu_id if args.method in attention_methods else args.gpu_ids
                    env = os.environ | {"CUDA_VISIBLE_DEVICES": visible_devices, "HF_HOME": str(PROJECT_ROOT / ".hf_cache")}
                    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True, env=env)
                wait_for_server(port, server, server_log)
        for name, manifest in manifests.items():
            dataset_dir = output_dir / name
            if use_registered(name):
                command = [str(args.python), "run.py", "--model", "DeepEyesV2-vllm", "--data", REGISTERED_DATASETS[name],
                           "--mode", "all", "--inference-mode", "agent", "--api-nproc", str(args.api_nproc),
                           "--judge", "exact_matching",
                           "--work-dir", str(dataset_dir), "--model-configs",
                           json.dumps({"DeepEyesV2-vllm": {"api_base": args.api_base, "max_tokens": args.max_tokens}})]
                print(f"[{name}] " + " ".join(command))
                if args.run:
                    (dataset_dir / "tool_observations").mkdir(parents=True, exist_ok=True)
                    env = os.environ | {"DEEPEYES_AGENT_TRACE_DIR": str((dataset_dir / "tool_observations").resolve())}
                    expected = registered_expected_rows(name, manifest)
                    completed = 0
                    for attempt in range(1, args.max_dataset_attempts + 1):
                        result = subprocess.run(command, cwd=args.deepeyes_kit, env=env, check=False)
                        if result.returncode == 0:
                            try:
                                completed, _ = write_official_spreadsheet_metrics(
                                    dataset_dir, REGISTERED_DATASETS[name], expected
                                )
                            except (FileNotFoundError, ValueError) as exc:
                                print(f"[{name}] cannot read released output yet: {exc}", file=sys.stderr)
                        status = {
                            "attempt": attempt,
                            "returncode": result.returncode,
                            "completed": completed,
                            "expected": expected,
                        }
                        (dataset_dir / "attempt_status.json").write_text(
                            json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                        )
                        if result.returncode == 0 and completed == expected:
                            break
                        if attempt < args.max_dataset_attempts:
                            print(f"[{name}] incomplete ({completed}/{expected}); resuming released VLMEvalKit progress.", flush=True)
                    else:
                        raise RuntimeError(
                            f"[{name}] remained incomplete after {args.max_dataset_attempts} attempts: {completed}/{expected}"
                        )
            else:
                if args.dry_run:
                    print(f"[{name}] released VLLMAPI agent adapter: manifest={manifest} output={dataset_dir}")
                elif args.run:
                    run_manifest_agent(args, name, manifest, dataset_dir)
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
