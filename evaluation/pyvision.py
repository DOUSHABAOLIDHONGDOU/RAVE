#!/usr/bin/env python3
"""Evaluate PyVision-Image-7B-RL on source test datasets and CrossHall-Bench.

This is a maintained wrapper around PyVision-RL's released
``evaluation/eval_gpt_pl.py``.  CrossHall-Bench is supplied only as its public
test JSON plus original image; the model produces a new tool trajectory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable


EVAL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_ROOT.parents[1]
RUNTIME_ROOT = EVAL_ROOT / "runtime"
PYVISION_ROOT = Path(
    os.environ.get("PYVISION_ROOT", PROJECT_ROOT / "third_party" / "PyVision-RL")
)
EVALUATOR = PYVISION_ROOT / "evaluation" / "official_evaluator"
NEW_METHOD_ROOT = PROJECT_ROOT / "rave"
MAXIMUM_CHORD_METHOD_SERVER = NEW_METHOD_ROOT / "server.py"
MAXIMUM_CHORD_METHOD_DEFINITION = PROJECT_ROOT / "docs" / "algorithm.md"
EVALUATOR_FAILURE_AUDIT = RUNTIME_ROOT / "pyvision_official_evaluator_failure_audit.py"
MMSTAR_OFFICIAL_BASELINE_PRESET = (
    EVAL_ROOT / "configs" / "pyvision_mmstar_official_baseline_v1.json"
)


def run_evaluator_process_group(command: list[str], env: dict[str, str]) -> int:
    """Run an evaluator and reap any multiprocessing descendants it leaves."""
    process = subprocess.Popen(
        command,
        cwd=EVALUATOR,
        env=env,
        start_new_session=True,
    )
    returncode = process.wait()
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return returncode
    time.sleep(0.5)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return returncode
MMSTAR_OFFICIAL_BASELINE_RUNNER = (
    RUNTIME_ROOT / "pyvision_mmstar_official_baseline_runner_v1.py"
)

# Shared by every dataset and by both the released baseline and train-free
# method endpoints. Dataset presets select method parameters only.
OFFICIAL_MAX_TOKENS_PER_TURN = 16000
OFFICIAL_MAX_MODEL_LEN = 128000
OFFICIAL_MAX_PIXELS_PER_IMAGE = 12845056
OFFICIAL_MAX_IMAGES = 50
SAFETY_MAX_TOOL_CALLS = 10
MANIFEST_ROOT = PROJECT_ROOT / "data" / "manifests"
MMSTAR_OFFICIAL_MANIFEST = MANIFEST_ROOT / "mmstar.json"
DEFAULT_VENV = Path(os.environ.get("RAVE_PYTHON_ENV", PROJECT_ROOT / ".venv"))
PUBLIC_EVAL_ROOT = MANIFEST_ROOT
PUBLIC_SUPPORT_ROOT = EVAL_ROOT
sys.path.insert(0, str(PUBLIC_SUPPORT_ROOT))
from public_eval_support import mme_official_score, mmevalpro_official_score, write_scored_artifacts
from public_eval_support import hallusionbench_official_style_score

PROXY_ENV_KEYS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "all_proxy",
)
EXPLICIT_ATTENTION_METHODS = frozenset(
    {"ours"}
)

DEFAULT_MANIFESTS = {
    "amber": MANIFEST_ROOT / "amber.json",
    "hrbench4k": MANIFEST_ROOT / "hrbench4k.json",
    "hrbench8k": MANIFEST_ROOT / "hrbench8k.json",
    "hallusionbench": MANIFEST_ROOT / "hallusionbench.json",
    "mmstar": MANIFEST_ROOT / "mmstar.json",
    "pope": MANIFEST_ROOT / "pope.json",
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
    "mmhal_bench": MANIFEST_ROOT / "mmhal_bench.json",
    "mathvista": MANIFEST_ROOT / "mathvista.json",
}
DATASET_ALIASES = {
    "hr-bench-4k": "hrbench4k", "hr-bench-8k": "hrbench8k",
    "hallusion": "hallusionbench", "v*bench": "vstar", "vbench": "vstar",
    "crosshall-bench": "crosshall", "crosshallbench": "crosshall",
    "ocr-bench": "ocrbench", "chart-qa": "chartqa",
    "realworld-qa": "realworldqa", "mme-realworld-lite": "mme_realworld_lite",
    "mme_realworld": "mme_realworld_lite", "zoom-bench": "zoombench",
    "mmeval-pro": "mmevalpro", "cv-bench": "cvbench",
    "mme-benchmark": "mme",
    "mmhal-bench": "mmhal_bench", "mmhal": "mmhal_bench",
    "math-vista": "mathvista",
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
    overrides: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --manifest {value!r}; expected DATASET=/absolute/path.json")
        name, raw_path = value.split("=", 1)
        names = canonical_datasets([name])
        if len(names) != 1:
            raise ValueError("A manifest override must name one dataset, not 'all'.")
        overrides[names[0]] = Path(raw_path).expanduser().resolve()
    return overrides



def read_manifest(path: Path) -> list[dict]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Cannot parse manifest {path}: {exc}") from exc
    if not isinstance(rows, list):
        raise ValueError(f"Manifest must be a JSON array: {path}")
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256_sidecar(path: Path) -> None:
    sidecar = Path(str(path) + ".sha256")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Missing frozen preset checksum: {sidecar}")
    fields = sidecar.read_text(encoding="utf-8").strip().split()
    if not fields:
        raise ValueError(f"Empty frozen preset checksum: {sidecar}")
    actual = sha256_file(path)
    if actual != fields[0]:
        raise ValueError(
            f"Frozen preset checksum mismatch: {path} has sha256={actual}, "
            f"expected {fields[0]}"
        )


def evaluator_entrypoint(method: str) -> Path:
    """Use deterministic failure materialization for Our Method."""
    if method in EXPLICIT_ATTENTION_METHODS:
        profile_override = os.environ.get("PYVISION_EVALUATOR_ENTRYPOINT")
        if profile_override:
            override_path = Path(profile_override).resolve()
            if not override_path.is_file():
                raise FileNotFoundError(
                    f"Missing PYVISION_EVALUATOR_ENTRYPOINT: {override_path}"
                )
            return override_path
        return EVALUATOR_FAILURE_AUDIT
    return EVALUATOR / "evaluation" / "eval_gpt_pl.py"


def apply_mmstar_official_baseline_frozen_preset(
    args: argparse.Namespace,
    datasets: list[str],
    manifests: dict[str, Path],
) -> dict[str, Any]:
    """Validate and resolve the exact released MMStar baseline protocol."""
    if datasets != ["mmstar"]:
        raise ValueError(
            "--method mmstar-official-baseline-frozen requires exactly --dataset mmstar"
        )
    if args.limit is not None:
        raise ValueError("The frozen MMStar baseline requires all 1,500 rows")
    if not MMSTAR_OFFICIAL_BASELINE_PRESET.is_file():
        raise FileNotFoundError(
            f"Missing frozen MMStar baseline preset: {MMSTAR_OFFICIAL_BASELINE_PRESET}"
        )
    verify_sha256_sidecar(MMSTAR_OFFICIAL_BASELINE_PRESET)
    preset = json.loads(
        MMSTAR_OFFICIAL_BASELINE_PRESET.read_text(encoding="utf-8")
    )
    tracked = {
        MMSTAR_OFFICIAL_BASELINE_RUNNER: preset["official_agent"]["runner_sha256"],
        EVALUATOR / "evaluation" / "eval_gpt_pl.py": preset["official_agent"][
            "evaluator_sha256"
        ],
        EVALUATOR / "prompt_template" / "prompt_template_vis.json": preset[
            "official_agent"
        ]["prompt_template_sha256"],
        PROJECT_ROOT / preset["reference_result"]["audit_path"]: preset[
            "reference_result"
        ]["audit_sha256"],
    }
    for path, expected in tracked.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"Frozen MMStar baseline dependency mismatch: {path} "
                f"has sha256={actual}, expected {expected}"
            )

    manifest = MMSTAR_OFFICIAL_MANIFEST.resolve()
    target = preset["target_manifest"]
    if sha256_file(manifest) != target["sha256"]:
        raise ValueError("Frozen MMStar baseline manifest checksum mismatch")
    if len(canonical_rows(manifest)) != int(target["rows"]):
        raise ValueError("Frozen MMStar baseline manifest must contain 1,500 rows")
    manifests["mmstar"] = manifest

    model = args.model.expanduser().resolve()
    expected_inventory = preset["checkpoint"]["file_name_size_inventory_sha256"]
    if directory_file_inventory_sha256(model) != expected_inventory:
        raise ValueError("Frozen PyVision checkpoint inventory mismatch")

    agent = preset["official_agent"]
    args.temperature = float(agent["temperature"])
    args.max_tokens = int(agent["max_tokens"])
    args.max_tool_calls = SAFETY_MAX_TOOL_CALLS
    args.vllm_max_model_len = int(agent["max_model_len"])
    args.vllm_max_num_seqs = int(agent["max_num_seqs"])
    args.vllm_max_images = int(agent["max_images_per_prompt"])
    args.vllm_gpu_memory_utilization = float(agent["gpu_memory_utilization"])
    args.api_workers = int(agent["api_workers"])
    args.max_dataset_attempts = int(agent["max_dataset_attempts"])
    return preset




def directory_file_inventory_sha256(path: Path) -> str:
    rows = sorted(
        (child.name, child.stat().st_size)
        for child in path.iterdir()
        if child.is_file()
    )
    payload = "".join(f"{name}\t{size}\n" for name, size in rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def manifest_semantic_sha256(path: Path) -> str:
    rows = canonical_rows(path)
    semantic_rows = [
        {
            "id": str(row["question_id"]),
            "text": row["text"],
            "label": row["label"],
            "category": row["category"],
        }
        for row in rows
    ]
    payload = json.dumps(
        semantic_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()














def write_our_method_run_config(
    output_dir: Path, args: argparse.Namespace, manifests: dict[str, Path]
) -> None:
    """Snapshot the unified maximum-chord method and released agent contract."""
    official_evaluator = EVALUATOR / "evaluation" / "eval_gpt_pl.py"
    prompt_template = EVALUATOR / "prompt_template" / "prompt_template_vis.json"
    tracked = {
        "runner": Path(__file__).resolve(),
        "method_server": MAXIMUM_CHORD_METHOD_SERVER.resolve(),
        "method_definition": MAXIMUM_CHORD_METHOD_DEFINITION.resolve(),
        "official_evaluator": official_evaluator.resolve(),
        "evaluator_failure_audit": EVALUATOR_FAILURE_AUDIT.resolve(),
        "official_prompt_template": prompt_template.resolve(),
    }
    snapshot = {
        "schema_version": 1,
        "method_name": "rave_greedy_fps_attention",
        "method_version": 1,
        "evaluation_stage": args.method_evaluation_stage,
        "resolved_method": args.method,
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
            "attention_layer_one_indexed": args.method_attention_layer,
            "controlled_tokens_per_visual_return": args.method_controlled_tokens,
            "sampling_seed": args.method_seed,
            "trigger": "every_visual_tool_return",
            "donor": "latest_crop_visual_tokens",
            "recipients": "original_image_and_previous_crops",
            "attention_stage": "post_softmax_pre_value",
            "recovery_fraction": 1.0,
            "model_dtype": args.method_dtype,
            "max_model_len": args.method_max_model_len,
            "max_pixels_per_image": args.method_max_pixels,
            "reduced_method_budget_authorized": args.allow_reduced_method_budget,
            "official_evaluator_temperature": args.temperature,
            "official_evaluator_max_tokens": args.max_tokens,
            "official_evaluator_max_images": OFFICIAL_MAX_IMAGES,
            "safety_max_tool_calls": args.max_tool_calls,
            "round_timeout_seconds": args.method_round_timeout_seconds,
            "sample_timeout_seconds": args.method_sample_timeout_seconds,
            "official_evaluator_api_workers": args.api_workers,
            "evaluator_entrypoint": str(EVALUATOR_FAILURE_AUDIT.resolve()),
            "deterministic_failure_policy": (
                "released evaluator plus max-model-len failure materialization"
            ),
            "prompt": args.prompt_name,
            "exe_code": True,
            "max_images": OFFICIAL_MAX_IMAGES,
        },
        "runtime": {
            "argv": sys.argv,
            "python": str(args.python),
            "gpu_id": args.method_gpu_id,
            "port": args.port,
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


def canonical_rows(path: Path) -> list[dict]:
    """Normalize public test manifests to the released evaluator schema."""
    normalized: list[dict] = []
    for index, row in enumerate(read_manifest(path)):
        item = dict(row)
        item["question_id"] = item.get("question_id", item.get("id"))
        item["text"] = item.get("text", item.get("question"))
        item["label"] = item.get("label", item.get("answer", item.get("gold")))
        image_ref = item.get("image_path", item.get("image"))
        if image_ref:
            item["image_path"] = str(resolve_manifest_image_path(path, image_ref))
        item.setdefault("category", "unknown")
        if not item.get("question_id") or not item.get("text") or item.get("label") is None:
            raise ValueError(f"row {index} cannot be normalized to question_id/text/label")
        normalized.append(item)
    return normalized


def validate_manifest(name: str, path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"[{name}] manifest is missing: {path}")
    rows = canonical_rows(path)
    missing_images = 0
    required = {"question_id", "text", "label", "category"}
    for index, row in enumerate(rows):
        absent = required - set(row)
        if absent:
            raise ValueError(f"[{name}] row {index} misses {sorted(absent)}")
        image_path = row.get("image_path")
        if not image_path:
            raise ValueError(f"[{name}] row {index} has no image_path")
        if not Path(image_path).is_file():
            missing_images += 1
    return len(rows), missing_images


def materialize_manifest(name: str, source: Path, output_dir: Path) -> Path:
    """Write a run-local canonical manifest when public fields need aliases."""
    rows = canonical_rows(source)
    source_rows = read_manifest(source)
    if source_rows == rows:
        return source
    prepared = output_dir / "prepared_manifests" / f"{name}.json"
    prepared.parent.mkdir(parents=True, exist_ok=True)
    prepared.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return prepared


def normalize_answer(value: object) -> str:
    """Score the discrete-answer datasets from the released evaluator output."""
    if isinstance(value, list):
        value = value[-1] if value else ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .")


def local_service_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Avoid routing localhost OpenAI-compatible calls through inherited proxies."""
    env = dict(os.environ)
    for key in PROXY_ENV_KEYS:
        env.pop(key, None)
    env["NO_PROXY"] = "localhost,127.0.0.1,::1"
    env["no_proxy"] = "localhost,127.0.0.1,::1"
    if extra:
        env.update(extra)
    return env


def write_metrics(
    dataset: str,
    result_path: Path,
    expected: int,
    metrics_path: Path,
    manifest_rows: list[dict] | None = None,
) -> tuple[int, int]:
    if not result_path.is_file():
        raise RuntimeError(f"Released evaluator did not write {result_path}")
    rows = read_manifest(result_path)
    if dataset == "chair":
        # CHAIR is a caption-level metric that is scored after distributed
        # shards are merged.  Worker-local metrics only certify rollout
        # completion; the official CHAIR_S/CHAIR_I scorer runs centrally.
        report = {
            "metric": "caption_generation_completion",
            "total": expected,
            "completed": len(rows),
            "missing": expected - len(rows),
            "technical_failures": sum(
                bool(row.get("skipped")) or row.get("status") == "technical_failure"
                for row in rows
            ),
            "official_chair_scoring": "deferred_until_distributed_merge",
        }
        metrics_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[metrics] {json.dumps(report, ensure_ascii=False)}", flush=True)
        return len(rows), 0
    if manifest_rows and (
        dataset == "hallusionbench" or any("scoring" in row for row in manifest_rows)
    ):
        scored_path = metrics_path.parent / "scored_results.json"
        report = write_scored_artifacts(
            manifest_rows,
            rows,
            lambda record: record.get("predicted_answer") or record.get("final_response", ""),
            scored_path,
        )
        report.update({
            "metric": "source_dataset_policy_score",
            "unparsed": sum(not normalize_answer(row.get("predicted_answer", "")) for row in rows),
            "skipped": sum(bool(row.get("skipped")) for row in rows),
        })
        if any(row.get("metadata", {}).get("source") in {"MMMU", "MathVista", "ScienceQA"} for row in manifest_rows):
            scored_rows = read_manifest(scored_path)
            (metrics_path.parent / "mmevalpro_official_score.json").write_text(
                json.dumps(mmevalpro_official_score(scored_rows), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if any(row.get("metadata", {}).get("source_dataset") == "MME" for row in manifest_rows):
            scored_rows = read_manifest(scored_path)
            (metrics_path.parent / "mme_official_score.json").write_text(
                json.dumps(mme_official_score(scored_rows), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if dataset == "hallusionbench":
            scored_rows = read_manifest(scored_path)
            hierarchy_fields = {
                "category", "subcategory", "visual_input", "set_id",
                "figure_id", "question_id",
            }
            if all(
                hierarchy_fields <= set(row.get("metadata", {}))
                for row in scored_rows
            ):
                aggregate = hallusionbench_official_style_score(scored_rows)
                report["official_aggregate"] = aggregate
                (metrics_path.parent / "hallusionbench_official_score.json").write_text(
                    json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            else:
                report["official_aggregate_status"] = (
                    "unavailable_from_shard_manifest; answer-level scoring retained"
                )
        if dataset == "mmhal_bench":
            by_id = {str(row["question_id"]): row for row in rows}
            judge_path = metrics_path.parent / "records_for_judge.jsonl"
            with judge_path.open("w", encoding="utf-8") as handle:
                for manifest_index, manifest_row in enumerate(manifest_rows):
                    question_id = str(manifest_row["question_id"])
                    if question_id not in by_id:
                        continue
                    record = dict(by_id[question_id])
                    record["manifest_index"] = manifest_index
                    record.setdefault("status", "ok")
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[metrics] {json.dumps(report, ensure_ascii=False)}", flush=True)
        return len(rows), int(report["correct"])
    correct = sum(
        normalize_answer(row.get("predicted_answer", "")) == normalize_answer(row.get("correct_answer", ""))
        for row in rows
    )
    report = {
        "metric": "exact_match_on_released_extracted_answer",
        "total": expected,
        "completed": len(rows),
        "correct": correct,
        "accuracy": correct / expected if expected else 0.0,
        "missing": expected - len(rows),
        "unparsed": sum(not normalize_answer(row.get("predicted_answer", "")) for row in rows),
        "skipped": sum(bool(row.get("skipped")) for row in rows),
    }
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[metrics] {json.dumps(report, ensure_ascii=False)}", flush=True)
    return len(rows), correct


def wait_for_server(port: int, process: subprocess.Popen[str], log_path: Path) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    # Match the DeepEyes runner's cold-checkpoint startup tolerance. Evaluation
    # settings and the released agent remain unchanged after service readiness.
    for _ in range(360):
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except Exception:
            if process.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                raise RuntimeError(f"PyVision vLLM exited early. Last log lines:\n{tail}")
            time.sleep(5)
    raise TimeoutError(f"PyVision vLLM did not become ready at {url}")


def main() -> None:
    default_python = DEFAULT_VENV / "bin" / "python"
    default_vllm = DEFAULT_VENV / "bin" / "vllm"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", default=["all"], help="Dataset alias(es), or all.")
    parser.add_argument("--manifest", action="append", default=[], metavar="DATASET=PATH",
                        help="Override a default JSON manifest; may be repeated.")
    parser.add_argument("--list-datasets", action="store_true")
    parser.add_argument("--validate", action="store_true", help="Validate manifests and source images, then exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print released evaluator commands without executing them.")
    parser.add_argument("--run", action="store_true", help="Run the released PyVision evaluator.")
    parser.add_argument("--start-server", action="store_true", help="Start and stop the local PyVision vLLM service for this run.")
    parser.add_argument(
        "--method",
        choices=["baseline", "ours"],
        default="baseline",
        help="baseline choices preserve released evaluation; ours uses RAVE.",
    )
    parser.add_argument(
        "--method-evaluation-stage",
        choices=[
            "zero_shot_transfer",
            "development_parameter_search",
            "final_heldout",
            "final_full_test",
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
        help="One-indexed decoder layer for Our Method (PyVision has 28 layers).",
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
    parser.add_argument("--method-gpu-id", default="0",
                        help="Physical GPU ID for the single-GPU Our Method endpoint.")
    parser.add_argument("--method-seed", type=int, default=44,
                        help="Base seed for deterministic per-trajectory sampling.")
    parser.add_argument("--method-max-model-len", type=int, default=OFFICIAL_MAX_MODEL_LEN)
    parser.add_argument(
        "--allow-reduced-method-budget",
        action="store_true",
        help=(
            "Allow an explicitly reduced max-model-len/max-pixels budget for "
            "Our Method diagnostic runs. Larger-than-official budgets remain forbidden."
        ),
    )
    parser.add_argument(
        "--method-dtype",
        choices=("float16", "bfloat16"),
        default="float16",
        help="Explicit dtype for the single-GPU HF attention-method server.",
    )
    parser.add_argument("--method-max-pixels", type=int, default=OFFICIAL_MAX_PIXELS_PER_IMAGE,
                        help="Per-image visual-token budget for Our Method evaluation.")
    parser.add_argument("--method-round-timeout-seconds", type=int, default=120,
                        help="Maximum generation time for one model turn.")
    parser.add_argument("--method-sample-timeout-seconds", type=int, default=300,
                        help="Maximum cumulative model-generation time for one sample.")
    parser.add_argument("--run-name", default=time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            os.environ.get(
                "PYVISION_MODEL", PROJECT_ROOT / "checkpoints" / "PyVision-Image-7B-RL"
            )
        ),
    )
    parser.add_argument("--python", type=Path, default=default_python if default_python.is_file() else Path(sys.executable))
    parser.add_argument("--vllm", type=Path, default=default_vllm if default_vllm.is_file() else Path("vllm"))
    parser.add_argument("--gpu-ids", default="0,1,2,3", help="Official released deployment uses four comma-separated GPUs.")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=float(os.environ.get("PYVISION_VLLM_GPU_MEMORY_UTILIZATION", "0.75")))
    parser.add_argument("--vllm-max-model-len", type=int, default=int(os.environ.get("PYVISION_VLLM_MAX_MODEL_LEN", str(OFFICIAL_MAX_MODEL_LEN))))
    parser.add_argument("--vllm-max-num-seqs", type=int, default=int(os.environ.get("PYVISION_VLLM_MAX_NUM_SEQS", "4")))
    parser.add_argument("--vllm-max-images", type=int, default=int(os.environ.get("PYVISION_VLLM_MAX_IMAGES", str(OFFICIAL_MAX_IMAGES))))
    parser.add_argument("--port", type=int, default=19092)
    parser.add_argument("--max-tokens", type=int, default=OFFICIAL_MAX_TOKENS_PER_TURN)
    parser.add_argument("--max-tool-calls", type=int, default=SAFETY_MAX_TOOL_CALLS,
                        help="Local safety cap; PyVision's official trajectory limit remains max_images=50.")
    parser.add_argument("--required-tool-calls", type=int, default=0,
                        help="Constrain each rollout to exactly this many tool calls via rejection sampling.")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="Released maintained-launcher sampling temperature (default: 0.6).")
    parser.add_argument("--prompt-name", default="vistool_with_img_info_v2",
                        help="Released evaluator prompt-template key.")
    parser.add_argument("--api-workers", type=int, default=4,
                        help="Number of parallel OpenAI-compatible evaluator workers.")
    parser.add_argument("--max-dataset-attempts", type=int, default=3,
                        help="Restart a dataset from saved official messages if its evaluator exits incomplete.")
    parser.add_argument("--limit", type=int, help="Limit each selected manifest for a one-off smoke test.")
    args = parser.parse_args()

    if args.list_datasets:
        for name, path in DEFAULT_MANIFESTS.items():
            print(f"{name:15} {path}")
        return
    try:
        datasets = canonical_datasets(args.dataset)
        overrides = parse_overrides(args.manifest)
    except ValueError as exc:
        parser.error(str(exc))
    manifests = {name: overrides.get(name, DEFAULT_MANIFESTS[name]) for name in datasets}
    frozen_baseline_preset = None
    if args.method == "mmstar-official-baseline-frozen":
        try:
            frozen_baseline_preset = apply_mmstar_official_baseline_frozen_preset(
                args, datasets, manifests
            )
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        print(
            "[frozen baseline preset] pyvision-mmstar-official-baseline-v1: "
            "official 1,500 rows; released agent and Python tool; "
            "temperature=0.6; legacy-budget reference=883/1500 (58.87%)",
            flush=True,
        )

    official_runtime = {
        "--max-tokens": (args.max_tokens, OFFICIAL_MAX_TOKENS_PER_TURN),
        "--vllm-max-model-len": (args.vllm_max_model_len, OFFICIAL_MAX_MODEL_LEN),
        "--vllm-max-images": (args.vllm_max_images, OFFICIAL_MAX_IMAGES),
        "--max-tool-calls": (args.max_tool_calls, SAFETY_MAX_TOOL_CALLS),
    }
    mismatches = [
        f"{flag}={actual} (required {required})"
        for flag, (actual, required) in official_runtime.items()
        if actual != required
    ]
    if mismatches:
        parser.error(
            "PyVision-RL uses one frozen official runtime profile for every dataset: "
            + "; ".join(mismatches)
        )

    reduced_method_budget = (
        args.method_max_model_len != OFFICIAL_MAX_MODEL_LEN
        or args.method_max_pixels != OFFICIAL_MAX_PIXELS_PER_IMAGE
    )
    if reduced_method_budget:
        reductions_are_valid = (
            0 < args.method_max_model_len <= OFFICIAL_MAX_MODEL_LEN
            and 0 < args.method_max_pixels <= OFFICIAL_MAX_PIXELS_PER_IMAGE
        )
        if not (
            args.allow_reduced_method_budget
            and args.method == "ours"
            and args.method_evaluation_stage
            in {"diagnostic", "development_parameter_search", "final_full_test"}
            and reductions_are_valid
        ):
            parser.error(
                "Reduced method budgets require --allow-reduced-method-budget with "
                "--method ours and an explicitly audited diagnostic, parameter-search, "
                "or final-test stage; budgets must be "
                "positive and no larger than the frozen official profile."
            )

    if args.validate:
        failed = False
        for name, path in manifests.items():
            try:
                rows, missing = validate_manifest(name, path)
                print(f"{name:15} rows={rows:<6} missing_images={missing:<6} manifest={path}")
                failed |= bool(missing)
            except Exception as exc:
                failed = True
                print(f"{name:15} INVALID: {exc}", file=sys.stderr)
        if failed:
            raise SystemExit(1)
        return

    if not args.run and not args.dry_run:
        parser.error("Choose --validate, --dry-run, --run, or --list-datasets.")
    if args.method in {"baseline", "mmstar-official-baseline-frozen"} and len(args.gpu_ids.split(",")) != 4:
        parser.error("PyVision's released deployment requires exactly four GPUs in --gpu-ids.")
    if args.method == "ours":
        if not MAXIMUM_CHORD_METHOD_SERVER.is_file():
            parser.error(f"Missing Our Method server: {MAXIMUM_CHORD_METHOD_SERVER}")
        if not MAXIMUM_CHORD_METHOD_DEFINITION.is_file():
            parser.error(f"Missing Our Method definition: {MAXIMUM_CHORD_METHOD_DEFINITION}")
    for name, path in manifests.items():
        validate_manifest(name, path)
    if not (EVALUATOR / "evaluation" / "eval_gpt_pl.py").is_file():
        parser.error(f"Missing released PyVision evaluator: {EVALUATOR}")

    output_dir = (args.output_dir or EVAL_ROOT / "results" / "pyvision" / args.run_name).resolve()
    if args.method == "mmstar-official-baseline-frozen":
        command = [
            str(args.python), str(MMSTAR_OFFICIAL_BASELINE_RUNNER),
            "--dataset", "mmstar",
            "--manifest", f"mmstar={manifests['mmstar']}",
            "--method", "baseline",
            "--model", str(args.model),
            "--python", str(args.python),
            "--vllm", str(args.vllm),
            "--gpu-ids", args.gpu_ids,
            "--port", str(args.port),
            "--output-dir", str(output_dir),
            "--run-name", args.run_name,
            "--temperature", str(args.temperature),
            "--max-tokens", str(args.max_tokens),
            "--max-tool-calls", str(args.max_tool_calls),
            "--api-workers", str(args.api_workers),
            "--max-dataset-attempts", str(args.max_dataset_attempts),
            "--vllm-gpu-memory-utilization", str(args.vllm_gpu_memory_utilization),
            "--vllm-max-model-len", str(args.vllm_max_model_len),
            "--vllm-max-num-seqs", str(args.vllm_max_num_seqs),
            "--vllm-max-images", str(args.vllm_max_images),
        ]
        if args.start_server:
            command.append("--start-server")
        command.append("--run" if args.run else "--dry-run")
        if args.run:
            output_dir.mkdir(parents=True, exist_ok=True)
            invocation = {
                "schema_version": 1,
                "preset": str(MMSTAR_OFFICIAL_BASELINE_PRESET.resolve()),
                "preset_sha256": sha256_file(MMSTAR_OFFICIAL_BASELINE_PRESET),
                "frozen_runner": str(MMSTAR_OFFICIAL_BASELINE_RUNNER.resolve()),
                "frozen_runner_sha256": sha256_file(MMSTAR_OFFICIAL_BASELINE_RUNNER),
                "reference_result": frozen_baseline_preset["reference_result"],
                "command": command,
            }
            (output_dir / "frozen_baseline_invocation.json").write_text(
                json.dumps(invocation, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        print("[frozen MMStar baseline pipeline] " + " ".join(command), flush=True)
        subprocess.run(command, check=True)
        return
    api_config = output_dir / "api_config_local.json"
    if args.run:
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.method == "ours":
            write_our_method_run_config(output_dir, args, manifests)
        api_config.write_text(json.dumps({"api_key": ["EMPTY"] * max(1, args.api_workers),
                                          "base_url": f"http://127.0.0.1:{args.port}/v1"}, indent=2) + "\n",
                              encoding="utf-8")
    server: subprocess.Popen[str] | None = None
    attention_methods = EXPLICIT_ATTENTION_METHODS
    server_log = output_dir / ("method_server.log" if args.method in attention_methods else "vllm_server.log")
    try:
        if args.start_server:
            if args.method in attention_methods:
                command = [
                    str(args.python), str(MAXIMUM_CHORD_METHOD_SERVER), "--model", str(args.model),
                    "--attention-layer", str(args.method_attention_layer), "--host", "127.0.0.1",
                    "--port", str(args.port), "--served-model-name", "pyvision-rl", "--gpu", "0",
                    "--seed", str(args.method_seed),
                    "--dtype", args.method_dtype,
                    "--max-model-len", str(args.method_max_model_len),
                    "--max-pixels", str(args.method_max_pixels), "--event-log",
                    str(output_dir / "rave_events.jsonl"),
                    "--max-new-tokens", str(args.max_tokens),
                    "--controlled-tokens", str(args.method_controlled_tokens),
                    "--round-timeout-seconds", str(args.method_round_timeout_seconds),
                    "--sample-timeout-seconds", str(args.method_sample_timeout_seconds),
                ]
            else:
                command = [str(args.vllm), "serve", str(args.model), "--served-model-name", "pyvision-rl",
                           "--host", "127.0.0.1", "--port", str(args.port), "--tensor-parallel-size", "4",
                           "--gpu-memory-utilization", str(args.vllm_gpu_memory_utilization),
                           "--max-model-len", str(args.vllm_max_model_len),
                           "--max-num-seqs", str(args.vllm_max_num_seqs),
                           "--limit-mm-per-prompt", f"image={args.vllm_max_images}",
                           "--trust-remote-code"]
            if args.dry_run:
                visible_devices = args.method_gpu_id if args.method in attention_methods else args.gpu_ids
                print("CUDA_VISIBLE_DEVICES=" + visible_devices + " " + " ".join(command))
            else:
                with server_log.open("w", encoding="utf-8") as log:
                    visible_devices = args.method_gpu_id if args.method in attention_methods else args.gpu_ids
                    env = local_service_env({"CUDA_VISIBLE_DEVICES": visible_devices, "HF_HOME": str(PROJECT_ROOT / ".hf_cache")})
                    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True, env=env)
                wait_for_server(args.port, server, server_log)
        for name, manifest in manifests.items():
            dataset_dir = output_dir / name
            manifest_rows = canonical_rows(manifest)
            if args.limit is not None:
                manifest_rows = manifest_rows[:args.limit]
            evaluator_manifest = manifest
            if args.limit is not None:
                evaluator_manifest = output_dir / "prepared_manifests" / f"{name}.json"
                if args.run:
                    evaluator_manifest.parent.mkdir(parents=True, exist_ok=True)
                    evaluator_manifest.write_text(
                        json.dumps(manifest_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
            elif args.run:
                evaluator_manifest = materialize_manifest(name, manifest, output_dir)
            elif any(key not in read_manifest(manifest)[0] for key in ("question_id", "text", "label")):
                evaluator_manifest = output_dir / "prepared_manifests" / f"{name}.json"
            evaluator_script = evaluator_entrypoint(args.method)
            command = [str(args.python), str(evaluator_script),
                       "--bench_type", "vstar", "--data_file_path", str(evaluator_manifest),
                       "--output_file_path", str(dataset_dir / "results.json"), "--prompt_template",
                       str(EVALUATOR / "prompt_template" / "prompt_template_vis.json"), "--prompt", args.prompt_name,
                       "--max_tokens", str(args.max_tokens), "--temperature", str(args.temperature), "--top_p", "1.0",
                       "--top_k", "20", "--min_p", "0.0", "--repetition_penalty", "1.0", "--messages_save_dir",
                       str(dataset_dir / "messages"), "--api_config_path", str(api_config), "--client_type", "openai",
                       "--api_name", "pyvision-rl", "--max_images",
                       str(OFFICIAL_MAX_IMAGES), "--max_tool_calls", str(args.max_tool_calls),
                       "--required_tool_calls", str(args.required_tool_calls)]
            if "no_tool" not in args.prompt_name:
                command.append("--exe_code")
            env = local_service_env({"PYTHONPATH": str(EVALUATOR) + os.pathsep + os.environ.get("PYTHONPATH", "")})
            print(f"[{name}] " + " ".join(command))
            if args.run:
                dataset_dir.mkdir(parents=True, exist_ok=True)
                expected = len(manifest_rows)
                completed = 0
                for attempt in range(1, args.max_dataset_attempts + 1):
                    returncode = run_evaluator_process_group(command, env)
                    if (dataset_dir / "results.json").is_file():
                        try:
                            completed, _ = write_metrics(
                                name,
                                dataset_dir / "results.json",
                                expected,
                                dataset_dir / "metrics.json",
                                manifest_rows,
                            )
                        except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
                            print(f"[{name}] cannot read attempt {attempt} output yet: {exc}", file=sys.stderr)
                    status = {
                        "attempt": attempt,
                        "returncode": returncode,
                        "completed": completed,
                        "expected": expected,
                    }
                    (dataset_dir / "attempt_status.json").write_text(
                        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                    if returncode == 0 and completed == expected:
                        break
                    if attempt < args.max_dataset_attempts:
                        print(f"[{name}] incomplete ({completed}/{expected}); restarting from official messages.", flush=True)
                else:
                    raise RuntimeError(f"[{name}] remained incomplete after {args.max_dataset_attempts} attempts: {completed}/{expected}")
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
