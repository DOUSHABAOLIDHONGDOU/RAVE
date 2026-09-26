#!/usr/bin/env python3
"""Unified Pixel-Reasoner evaluation entrypoint for baselines and Our Method."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = Path(__file__).resolve().parent
RUNTIME_ROOT = EVAL_ROOT / "pixel_reasoner"
PUBLIC_ROOT = PROJECT_ROOT / "data" / "manifests"
BASELINE_RUNNER = RUNTIME_ROOT / "pixel_reasoner_generic_baseline.py"
METHOD_RUNNER = RUNTIME_ROOT / "pixel_reasoner_endpoint_runner.py"
FINALIZER = RUNTIME_ROOT / "finalize_pixel_reasoner.py"
METHOD_SERVER = PROJECT_ROOT / "rave" / "server.py"
FROZEN_PRESET = EVAL_ROOT / "configs" / "pixelreasoner_official_baseline_v1.json"
FROZEN_DATASETS = ("mmevalpro", "cvbench", "ocrbench", "hallusionbench")
HALLUSION_OURS_TEMP010_METHOD = "hallusionbench-ours-temp010-frozen"
HALLUSION_OURS_TEMP010_PRESET = (
    EVAL_ROOT
    / "configs"
    / "pixelreasoner_hallusionbench_maximum_chord_temp010_frozen.json"
)
MMHAL_OURS_TEMP008_TOK03_METHOD = "mmhal-bench-ours-temp008-tok03-frozen"
MMHAL_OURS_TEMP008_TOK03_PRESET = (
    EVAL_ROOT
    / "configs"
    / "pixelreasoner_mmhal_maximum_chord_temp008_tok03_frozen.json"
)
POPE_RANDOM_OURS_VLLM_METHOD = "pope-random-ours-vllm-frozen"
POPE_RANDOM_OURS_VLLM_PRESET = (
    EVAL_ROOT / "configs" / "pixelreasoner_pope_random_vllm_hook_frozen.json"
)
POPE_RANDOM_OURS_VLLM_RUNNER = (
    PROJECT_ROOT / "rave" / "pixelreasoner_vllm_hook.py"
)


@dataclass(frozen=True)
class DatasetSpec:
    manifest: Path
    score: str


DATASETS = {
    "amber": DatasetSpec(PUBLIC_ROOT / "amber.json", "AMBER discriminative"),
    "hrbench4k": DatasetSpec(PUBLIC_ROOT / "hrbench4k.json", "MCQ accuracy"),
    "hrbench8k": DatasetSpec(PUBLIC_ROOT / "hrbench8k.json", "MCQ accuracy"),
    "hallusionbench": DatasetSpec(
        PUBLIC_ROOT / "hallusionbench.json", "aAcc/qAcc/fAcc"
    ),
    "mmstar": DatasetSpec(PUBLIC_ROOT / "mmstar.json", "MCQ accuracy"),
    "pope": DatasetSpec(PUBLIC_ROOT / "pope.json", "accuracy/F1 by split"),
    "vstar": DatasetSpec(PUBLIC_ROOT / "vstar.json", "MCQ accuracy"),
    "crosshall": DatasetSpec(
        PUBLIC_ROOT / "crosshall.json", "final answer + external CCP/CCI judge"
    ),
    "haloquest": DatasetSpec(PUBLIC_ROOT / "haloquest.json", "source policy"),
    "ocrbench": DatasetSpec(PUBLIC_ROOT / "ocrbench.json", "OCRBench score"),
    "chartqa": DatasetSpec(PUBLIC_ROOT / "chartqa.json", "relaxed accuracy"),
    "mathvista": DatasetSpec(PUBLIC_ROOT / "mathvista.json", "MathVista accuracy"),
    "realworldqa": DatasetSpec(PUBLIC_ROOT / "realworldqa.json", "MCQ accuracy"),
    "mme_realworld_lite": DatasetSpec(
        PUBLIC_ROOT / "mme_realworld_lite.json", "MCQ accuracy"
    ),
    "zoombench": DatasetSpec(PUBLIC_ROOT / "zoombench.json", "MCQ accuracy"),
    "mmevalpro": DatasetSpec(PUBLIC_ROOT / "mmevalpro.json", "official aggregate"),
    "cvbench": DatasetSpec(PUBLIC_ROOT / "cvbench.json", "accuracy by split/task"),
    "mme": DatasetSpec(PUBLIC_ROOT / "mme.json", "MME accuracy/accuracy+"),
    "mme_hall": DatasetSpec(
        PUBLIC_ROOT / "mme.json", "MME-Hall Total (existence/count/position/color)"
    ),
    "mmhal_bench": DatasetSpec(
        PUBLIC_ROOT / "mmhal_bench.json", "official GPT judge Hallucination Rate/Score"
    ),
}

ALIASES = {
    "hr-bench-4k": "hrbench4k",
    "hr-bench-8k": "hrbench8k",
    "hallusion": "hallusionbench",
    "hallusion-bench": "hallusionbench",
    "v*bench": "vstar",
    "vbench": "vstar",
    "crosshall-bench": "crosshall",
    "crosshallbench": "crosshall",
    "halo-quest": "haloquest",
    "ocr-bench": "ocrbench",
    "chart-qa": "chartqa",
    "math-vista": "mathvista",
    "realworld-qa": "realworldqa",
    "mme-realworld-lite": "mme_realworld_lite",
    "mme_realworld": "mme_realworld_lite",
    "zoom-bench": "zoombench",
    "mmeval-pro": "mmevalpro",
    "cv-bench": "cvbench",
    "mme-benchmark": "mme",
    "mme-hall": "mme_hall",
    "mmehall": "mme_hall",
    "mmhal": "mmhal_bench",
    "mmhal-bench": "mmhal_bench",
}

MME_HALL_SUBTASKS = frozenset({"existence", "count", "position", "color"})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_datasets(values: Iterable[str], frozen: bool = False) -> list[str]:
    selected: list[str] = []
    for raw in values:
        key = ALIASES.get(raw.lower(), raw.lower())
        if key == "all":
            selected.extend(FROZEN_DATASETS if frozen else DATASETS)
        elif key in DATASETS:
            selected.append(key)
        else:
            raise ValueError(f"Unknown dataset {raw!r}; use --list-datasets.")
    selected = list(dict.fromkeys(selected))
    if frozen:
        invalid = [name for name in selected if name not in FROZEN_DATASETS]
        if invalid:
            raise ValueError(
                "baseline-frozen only contains: " + ", ".join(FROZEN_DATASETS)
            )
    return selected


def parse_overrides(values: list[str]) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --manifest {value!r}; expected DATASET=PATH")
        name, raw_path = value.split("=", 1)
        dataset = canonical_datasets([name])[0]
        overrides[dataset] = Path(raw_path).expanduser().resolve()
    return overrides


def relocate_image(path: Path, manifest: Path) -> Path:
    if not path.is_absolute():
        return (manifest.parent / path).resolve()
    try:
        if path.is_file():
            return path
    except OSError:
        # A manifest may retain another host's absolute prefix. Continue to
        # project-relative relocation when that prefix is not traversable.
        pass
    parts = path.parts
    for index in range(len(parts) - 1):
        if parts[index : index + 2] == ("data", "eval_inputs"):
            relocated = PROJECT_ROOT.joinpath(*parts[index:])
            if relocated.is_file():
                return relocated
        if parts[index] in {"official_sources", "outputs", "myproject"}:
            relocated = PROJECT_ROOT.joinpath(*parts[index:])
            if relocated.is_file():
                return relocated
    return path


def canonical_rows(path: Path) -> list[dict[str, Any]]:
    raw = read_json(path)
    if not isinstance(raw, list):
        raise ValueError(f"Manifest must be a JSON array: {path}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest row {index} is not an object: {path}")
        row = dict(item)
        question_id = str(row.get("question_id", row.get("id", "")))
        text = str(row.get("text", row.get("question", "")))
        label = str(row.get("label", row.get("answer", row.get("gold", ""))))
        image_ref = str(row.get("image_path", row.get("image", "")))
        if not question_id or not text or not label or not image_ref:
            raise ValueError(
                f"Manifest row {index} misses id, question, gold, or image: {path}"
            )
        if question_id in seen:
            raise ValueError(f"Duplicate question_id {question_id!r}: {path}")
        seen.add(question_id)
        row.update(
            {
                "question_id": question_id,
                "text": text,
                "label": label,
                "image_path": str(relocate_image(Path(image_ref).expanduser(), path)),
                "category": str(row.get("category", "unknown")),
            }
        )
        rows.append(row)
    return rows


def dataset_rows(name: str, path: Path) -> list[dict[str, Any]]:
    rows = canonical_rows(path)
    if name == "mme_hall":
        rows = [
            row
            for row in rows
            if str(row.get("metadata", {}).get("subtask", row.get("category", "")))
            in MME_HALL_SUBTASKS
        ]
        if len(rows) != 240:
            raise ValueError(
                f"MME-Hall requires 240 official rows, found {len(rows)} in {path}"
            )
    return rows


def validate_manifest(name: str, path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"[{name}] missing manifest: {path}")
    rows = dataset_rows(name, path)
    missing = sum(not Path(row["image_path"]).is_file() for row in rows)
    return len(rows), missing


def materialize_manifest(
    name: str, path: Path, output_dir: Path, limit: int | None
) -> Path:
    rows = dataset_rows(name, path)
    if limit is not None:
        rows = rows[:limit]
    target = output_dir / "prepared_manifests" / f"{name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return target


def verify_frozen(datasets: list[str]) -> dict[str, Any]:
    sidecar = Path(str(FROZEN_PRESET) + ".sha256")
    if not FROZEN_PRESET.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"Missing frozen preset or sidecar: {FROZEN_PRESET}")
    expected_hash, recorded_name = sidecar.read_text(encoding="utf-8").split()
    if recorded_name != FROZEN_PRESET.name:
        raise ValueError("Frozen preset sidecar names a different file")
    if sha256_file(FROZEN_PRESET) != expected_hash:
        raise ValueError("Frozen preset checksum mismatch")
    preset = read_json(FROZEN_PRESET)
    if preset.get("status") != "FROZEN_FINAL_BASELINE":
        raise ValueError("Frozen preset status is not final")
    for item in preset["implementation"]:
        path = PROJECT_ROOT / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Frozen implementation mismatch: {path}")
    reports: dict[str, Any] = {}
    for name in datasets:
        item = preset["datasets"][name]
        manifest = PROJECT_ROOT / item["manifest"]["path"]
        if not manifest.is_file() or sha256_file(manifest) != item["manifest"]["sha256"]:
            raise ValueError(f"Frozen manifest mismatch: {manifest}")
        for artifact in item["artifacts"]:
            path = PROJECT_ROOT / artifact["path"]
            if not path.is_file():
                raise FileNotFoundError(f"Frozen artifact is missing: {path}")
            if sha256_file(path) != artifact["sha256"]:
                raise ValueError(f"Frozen artifact checksum mismatch: {path}")
        metrics = read_json(PROJECT_ROOT / item["metrics_path"])
        completion = read_json(PROJECT_ROOT / item["completion_path"])
        expected = item["reference"]
        observed = {
            "completed": metrics["completed"],
            "correct": metrics["correct"],
            "accuracy": metrics["accuracy"],
            "technical_failures": metrics["technical_failures"],
            "unparsed": metrics["unparsed"],
            "tool_calls": metrics["tool_calls"],
        }
        if observed != expected or completion.get("complete") is not True:
            raise ValueError(f"Frozen reference metrics mismatch: {name}")
        reports[name] = observed
        print(
            f"[frozen:{name}] completed={observed['completed']} "
            f"correct={observed['correct']} accuracy={100 * observed['accuracy']:.2f}% "
            f"sha256=ok",
            flush=True,
        )
    return reports


def verify_sha256_sidecar(path: Path) -> None:
    sidecar = Path(str(path) + ".sha256")
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"Missing frozen preset or sidecar: {path}")
    fields = sidecar.read_text(encoding="utf-8").strip().split()
    if len(fields) != 2 or fields[1] != path.name:
        raise ValueError(f"Invalid frozen preset sidecar: {sidecar}")
    actual = sha256_file(path)
    if actual != fields[0]:
        raise ValueError(
            f"Frozen preset checksum mismatch: {path} has sha256={actual}, "
            f"expected {fields[0]}"
        )


def verify_hallusion_ours_temp010_frozen(
    args: argparse.Namespace,
    datasets: list[str],
) -> dict[str, Any]:
    if datasets != ["hallusionbench"]:
        raise ValueError(
            f"--method {HALLUSION_OURS_TEMP010_METHOD} requires exactly "
            "--dataset hallusionbench"
        )
    if args.limit is not None or args.manifest:
        raise ValueError("The frozen HallusionBench method forbids --limit and --manifest")

    verify_sha256_sidecar(HALLUSION_OURS_TEMP010_PRESET)
    preset = read_json(HALLUSION_OURS_TEMP010_PRESET)
    if preset.get("status") != "FROZEN_FULL_TEST_PARAMETER_SEARCH":
        raise ValueError("Frozen HallusionBench method preset has an invalid status")

    for item in preset["implementation"]:
        path = PROJECT_ROOT / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Frozen implementation mismatch: {path}")

    checkpoint = args.model_path.expanduser().resolve()
    for item in preset["checkpoint"]["files"]:
        path = checkpoint / item["name"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Frozen checkpoint mismatch: {path}")

    dataset = preset["dataset"]
    manifest = PROJECT_ROOT / dataset["manifest"]["path"]
    if not manifest.is_file() or sha256_file(manifest) != dataset["manifest"]["sha256"]:
        raise ValueError(f"Frozen manifest mismatch: {manifest}")
    if len(dataset_rows("hallusionbench", manifest)) != dataset["manifest"]["rows"]:
        raise ValueError("Frozen HallusionBench manifest row count mismatch")

    for item in preset["reference_result"]["artifacts"]:
        path = PROJECT_ROOT / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Frozen result artifact mismatch: {path}")

    metrics = read_json(PROJECT_ROOT / dataset["metrics_path"])
    completion = read_json(PROJECT_ROOT / dataset["completion_path"])
    reference = preset["reference_result"]["metrics"]
    aggregate = metrics.get("official_aggregate", {})
    observed = {
        "completed": metrics.get("completed"),
        "correct": metrics.get("correct"),
        "accuracy": metrics.get("accuracy"),
        "technical_failures": metrics.get("technical_failures"),
        "unparsed": metrics.get("unparsed"),
        "tool_calls": metrics.get("tool_calls"),
        "aAcc": aggregate.get("aAcc"),
        "qAcc": aggregate.get("qAcc"),
        "fAcc": aggregate.get("fAcc"),
    }
    if observed != reference or completion.get("complete") is not True:
        raise ValueError("Frozen HallusionBench method reference metrics mismatch")
    print(
        "[frozen:hallusionbench-ours-temp010] "
        f"completed={observed['completed']} correct={observed['correct']} "
        f"aAcc={observed['aAcc']['accuracy']:.2f}% sha256=ok "
        "scope=full-test-parameter-search",
        flush=True,
    )
    return preset


def apply_hallusion_ours_temp010_frozen(
    args: argparse.Namespace,
    manifests: dict[str, Path],
    preset: dict[str, Any],
) -> None:
    parameters = preset["parameters"]
    runtime = parameters["runtime"]
    decoding = parameters["decoding"]
    method = parameters["method"]

    manifests["hallusionbench"] = (
        PROJECT_ROOT / preset["dataset"]["manifest"]["path"]
    ).resolve()
    args.attention_layer = int(method["attention_layer_one_indexed"])
    args.controlled_tokens = int(method["controlled_tokens_per_visual_return"])
    args.all_attention_layers = False
    args.method_max_model_len = int(runtime["max_model_len"])
    args.method_max_pixels = int(runtime["max_pixels"])
    args.rollout_max_pixels = int(runtime["rollout_max_pixels"])
    args.method_max_new_tokens = int(runtime["max_new_tokens_per_turn"])
    args.method_context_stop = int(runtime["context_stop"])
    args.temperature = float(decoding["temperature"])
    args.top_p = float(decoding["top_p"])
    args.seed = int(decoding["seed_base"])
    args.batch_size = int(runtime["batch_size"])
    args.api_workers = int(runtime["api_workers"])
    args.timeout_seconds = float(runtime["timeout_seconds"])
    args.max_attempts = int(runtime["max_attempts"])
    if not args.method_base_url:
        args.start_server = True
    args.method = "ours"


def verify_mmhal_ours_temp008_tok03_frozen(
    args: argparse.Namespace,
    datasets: list[str],
) -> dict[str, Any]:
    if datasets != ["mmhal_bench"]:
        raise ValueError(
            f"--method {MMHAL_OURS_TEMP008_TOK03_METHOD} requires exactly "
            "--dataset mmhal_bench"
        )
    if args.limit is not None or args.manifest:
        raise ValueError("The frozen MMHal-Bench method forbids --limit and --manifest")

    verify_sha256_sidecar(MMHAL_OURS_TEMP008_TOK03_PRESET)
    preset = read_json(MMHAL_OURS_TEMP008_TOK03_PRESET)
    if preset.get("status") != "FROZEN_FULL_TEST_PARAMETER_SEARCH":
        raise ValueError("Frozen MMHal-Bench method preset has an invalid status")

    for item in preset["implementation"]:
        path = PROJECT_ROOT / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Frozen implementation mismatch: {path}")

    checkpoint = args.model_path.expanduser().resolve()
    for item in preset["checkpoint"]["files"]:
        path = checkpoint / item["name"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Frozen checkpoint mismatch: {path}")

    dataset = preset["dataset"]
    manifest = PROJECT_ROOT / dataset["manifest"]["path"]
    if not manifest.is_file() or sha256_file(manifest) != dataset["manifest"]["sha256"]:
        raise ValueError(f"Frozen manifest mismatch: {manifest}")
    if len(dataset_rows("mmhal_bench", manifest)) != dataset["manifest"]["rows"]:
        raise ValueError("Frozen MMHal-Bench manifest row count mismatch")

    for item in preset["reference_result"]["artifacts"]:
        path = PROJECT_ROOT / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Frozen result artifact mismatch: {path}")

    summary = read_json(PROJECT_ROOT / dataset["metrics_path"])
    method_key = preset["reference_result"]["method_key"]
    observed_method = summary.get("methods", {}).get(method_key, {})
    observed = {
        "n": observed_method.get("n"),
        "score": observed_method.get("score"),
        "hallucination_count": observed_method.get("hallucination_count"),
        "hallucination_rate": observed_method.get("hallucination_rate"),
    }
    if observed != preset["reference_result"]["metrics"]:
        raise ValueError("Frozen MMHal-Bench method reference metrics mismatch")
    print(
        "[frozen:mmhal-bench-ours-temp008-tok03] "
        f"completed={observed['n']} hall={observed['hallucination_count']}/"
        f"{observed['n']} HallRate={observed['hallucination_rate']:.2f}% "
        f"Score={observed['score']:.4f} sha256=ok "
        "scope=full-test-parameter-search",
        flush=True,
    )
    return preset


def apply_mmhal_ours_temp008_tok03_frozen(
    args: argparse.Namespace,
    manifests: dict[str, Path],
    preset: dict[str, Any],
) -> None:
    parameters = preset["parameters"]
    runtime = parameters["runtime"]
    decoding = parameters["decoding"]
    method = parameters["method"]

    manifests["mmhal_bench"] = (
        PROJECT_ROOT / preset["dataset"]["manifest"]["path"]
    ).resolve()
    args.attention_layer = int(method["attention_layer_one_indexed"])
    args.controlled_tokens = int(method["controlled_tokens_per_visual_return"])
    args.all_attention_layers = False
    args.method_max_model_len = int(runtime["max_model_len"])
    args.method_max_pixels = int(runtime["max_pixels"])
    args.rollout_max_pixels = int(runtime["rollout_max_pixels"])
    args.method_max_new_tokens = int(runtime["max_new_tokens_per_turn"])
    args.method_context_stop = int(runtime["context_stop"])
    args.temperature = float(decoding["temperature"])
    args.top_p = float(decoding["top_p"])
    args.seed = int(decoding["seed_base"])
    args.batch_size = int(runtime["batch_size"])
    args.api_workers = int(runtime["api_workers"])
    args.timeout_seconds = float(runtime["timeout_seconds"])
    args.max_attempts = int(runtime["max_attempts"])
    if not args.method_base_url:
        args.start_server = True
    args.method = "ours"


def verify_pope_random_ours_vllm_frozen(
    args: argparse.Namespace,
    datasets: list[str],
) -> dict[str, Any]:
    if datasets != ["pope"]:
        raise ValueError(
            f"--method {POPE_RANDOM_OURS_VLLM_METHOD} requires exactly --dataset pope"
        )
    if args.limit is not None or args.manifest:
        raise ValueError("The frozen POPE Random method forbids --limit and --manifest")
    if args.start_server or args.method_base_url:
        raise ValueError("The frozen POPE Random vLLM method does not use an endpoint")

    verify_sha256_sidecar(POPE_RANDOM_OURS_VLLM_PRESET)
    preset = read_json(POPE_RANDOM_OURS_VLLM_PRESET)
    if preset.get("status") != "FROZEN_DEV_SELECTED_FULL_TEST":
        raise ValueError("Frozen POPE Random method preset has an invalid status")

    for item in preset["implementation"]:
        path = PROJECT_ROOT / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Frozen implementation mismatch: {path}")

    checkpoint = args.model_path.expanduser().resolve()
    for item in preset["checkpoint"]["files"]:
        path = checkpoint / item["name"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Frozen checkpoint mismatch: {path}")

    for split_name in ("development", "full_test"):
        split = preset[split_name]
        manifest = PROJECT_ROOT / split["manifest"]["path"]
        if not manifest.is_file() or sha256_file(manifest) != split["manifest"]["sha256"]:
            raise ValueError(f"Frozen {split_name} manifest mismatch: {manifest}")
        if len(dataset_rows("pope", manifest)) != split["manifest"]["rows"]:
            raise ValueError(f"Frozen {split_name} manifest row count mismatch")
        for item in split["artifacts"]:
            path = PROJECT_ROOT / item["path"]
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise ValueError(f"Frozen {split_name} artifact mismatch: {path}")

    full_test = preset["full_test"]
    metrics = read_json(PROJECT_ROOT / full_test["metrics_path"])
    completion = read_json(PROJECT_ROOT / full_test["completion_path"])
    aggregate = metrics.get("official_aggregate", {})
    observed = {
        "completed": metrics.get("completed"),
        "correct": metrics.get("correct"),
        "accuracy": aggregate.get("accuracy"),
        "precision": aggregate.get("precision"),
        "recall": aggregate.get("recall"),
        "f1": aggregate.get("f1"),
        "unknown_predictions": aggregate.get("unknown_predictions"),
        "technical_failures": metrics.get("technical_failures"),
        "unparsed": metrics.get("unparsed"),
        "tool_calls": metrics.get("tool_calls"),
    }
    if observed != full_test["reference_metrics"] or completion.get("complete") is not True:
        raise ValueError("Frozen POPE Random reference metrics mismatch")
    print(
        "[frozen:pope-random-ours-vllm] "
        f"completed={observed['completed']} correct={observed['correct']} "
        f"accuracy={observed['accuracy']:.2f}% f1={observed['f1']:.2f}% "
        "sha256=ok scope=dev-selected-full-test",
        flush=True,
    )
    return preset


def merge_vllm_hook_shards(
    dataset_output: Path,
    shard_indices: list[int],
    expected_rows: int,
) -> None:
    records_output = dataset_output / "records"
    records_output.mkdir(parents=True, exist_ok=True)
    copied: set[str] = set()
    for shard in shard_indices:
        shard_records = dataset_output / "shards" / f"shard_{shard:02d}" / "records"
        if not shard_records.is_dir():
            raise FileNotFoundError(f"Missing completed shard records: {shard_records}")
        for source in sorted(shard_records.glob("*.json")):
            if source.name in copied:
                raise ValueError(f"Duplicate record across shards: {source.name}")
            copied.add(source.name)
            shutil.copy2(source, records_output / source.name)
    if len(copied) != expected_rows:
        raise ValueError(
            f"Frozen POPE Random merge expected {expected_rows} records, found {len(copied)}"
        )
















def wait_for_server(base_url: str, process: subprocess.Popen[str], log_path: Path) -> None:
    url = base_url.rstrip("/") + "/models"
    for _ in range(360):
        try:
            with urlopen(url, timeout=2):
                return
        except Exception:
            if process.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                raise RuntimeError(f"Method server exited early:\n{tail}")
            time.sleep(5)
    raise TimeoutError(f"Method server did not become ready: {url}")


def run_parallel_jobs(
    jobs: list[tuple[list[str], Path]], gpu_ids: list[str], max_parallel: int
) -> None:
    active: list[tuple[subprocess.Popen[str], Any, Path]] = []
    pending = list(jobs)
    next_slot = 0
    while pending or active:
        while pending and len(active) < max_parallel:
            command, log_path = pending.pop(0)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("a", encoding="utf-8")
            env = dict(os.environ)
            if gpu_ids:
                env["CUDA_VISIBLE_DEVICES"] = gpu_ids[next_slot % len(gpu_ids)]
                next_slot += 1
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            active.append((process, handle, log_path))
        time.sleep(1)
        remaining: list[tuple[subprocess.Popen[str], Any, Path]] = []
        for process, handle, log_path in active:
            code = process.poll()
            if code is None:
                remaining.append((process, handle, log_path))
                continue
            handle.close()
            if code != 0:
                for other, other_handle, _ in active:
                    if other is not process and other.poll() is None:
                        other.terminate()
                    if not other_handle.closed:
                        other_handle.close()
                raise RuntimeError(f"Pixel-Reasoner shard failed ({code}); see {log_path}")
        active = remaining


def method_server_command(args: argparse.Namespace, output_dir: Path) -> list[str]:
    command = [
        str(args.server_python),
        str(args.method_server),
        "--model",
        str(args.model_path),
        "--attention-layer",
        str(args.attention_layer),
        "--controlled-tokens",
        str(args.controlled_tokens),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--served-model-name",
        args.served_model,
        "--seed",
        str(args.seed),
        "--gpu",
        args.method_gpu,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(args.method_max_model_len),
        "--max-pixels",
        str(args.method_max_pixels),
        "--max-new-tokens",
        str(args.method_max_new_tokens),
        "--event-log",
        str(output_dir / "rave_events.jsonl"),
    ]
    if args.all_attention_layers:
        command.append("--all-attention-layers")
    if args.disable_method_controller:
        command.append("--disable-controller")
    command.extend(args.method_server_arg)
    return command






def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", default=["all"])
    parser.add_argument("--manifest", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--list-datasets", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--method",
        choices=(
            "baseline",
            "ours",
        ),
        default="baseline",
    )
    parser.add_argument("--model-path", type=Path, default=Path(os.environ.get(
        "PIXEL_REASONER_MODEL", PROJECT_ROOT / "checkpoints/PixelReasoner-RL-v1"
    )))
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    default_server_python = Path(
        os.environ.get("RAVE_PYTHON_ENV", PROJECT_ROOT / ".venv")
    ) / "bin" / "python"
    parser.add_argument(
        "--server-python",
        type=Path,
        default=default_server_python if default_server_python.is_file() else Path(sys.executable),
    )
    parser.add_argument(
        "--method-server",
        type=Path,
        default=METHOD_SERVER,
        help="Attention-method endpoint implementation; defaults to RAVE.",
    )
    parser.add_argument(
        "--method-server-arg",
        action="append",
        default=[],
        help="Additional argument forwarded verbatim to the method server.",
    )
    parser.add_argument("--gpu-ids", default="0")
    parser.add_argument("--num-shards", type=int, default=0)
    parser.add_argument(
        "--shard-index",
        type=int,
        help="Run only this shard; intended for distributed Our Method workers.",
    )
    parser.add_argument(
        "--skip-finalize",
        action="store_true",
        help="Leave finalization to a collector after all distributed shards finish.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/pixelreasoner")
    parser.add_argument("--run-name", default=time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--method-base-url")
    parser.add_argument("--method-api-key", default="EMPTY")
    parser.add_argument("--served-model", default="pixel-reasoner-ours")
    parser.add_argument("--api-workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--start-server", action="store_true")
    parser.add_argument(
        "--disable-method-controller",
        action="store_true",
        help="Disable attention hooks in the method endpoint for matched-control audits.",
    )
    parser.add_argument("--port", type=int, default=8019)
    parser.add_argument("--method-gpu", default="0")
    parser.add_argument(
        "--method-max-pixels",
        type=int,
        default=4014080,
        help="Maximum image pixels used by the HF/SDPA method server.",
    )
    parser.add_argument(
        "--method-max-model-len",
        type=int,
        default=18192,
        help="Context limit used by the HF/SDPA method server.",
    )
    parser.add_argument(
        "--method-max-new-tokens",
        type=int,
        default=2048,
        help="Per-round generation limit used by the method server and endpoint runner.",
    )
    parser.add_argument(
        "--method-context-stop",
        type=int,
        default=12088,
        help="Stop before executing another tool when prompt plus output exceeds this value.",
    )
    parser.add_argument(
        "--rollout-max-pixels",
        type=int,
        help="Optional unified original/crop pixel cap used by the rollout image processor.",
    )
    parser.add_argument(
        "--attention-layer",
        type=int,
        default=14,
        help="One-indexed decoder layer; the frozen default is layer 14.",
    )
    parser.add_argument(
        "--all-attention-layers",
        action="store_true",
        help="Search-only ablation that intervenes independently at every decoder layer.",
    )
    parser.add_argument(
        "--controlled-tokens",
        type=int,
        default=32,
        help="Post-tool prediction steps; the paper default is 32.",
    )
    args = parser.parse_args()

    if args.list_datasets:
        for name, spec in DATASETS.items():
            state = "frozen" if name in FROZEN_DATASETS else "registered"
            print(f"{name:20s} {state:10s} {spec.score:34s} {spec.manifest}")
        return
    actions = sum((args.validate, args.dry_run, args.run))
    if actions != 1:
        parser.error("Choose exactly one of --validate, --dry-run, or --run.")
    try:
        if args.dataset == ["all"] and args.method in {
            HALLUSION_OURS_TEMP010_METHOD,
            MMHAL_OURS_TEMP008_TOK03_METHOD,
            POPE_RANDOM_OURS_VLLM_METHOD,
        }:
            frozen_method_dataset = {
                HALLUSION_OURS_TEMP010_METHOD: "hallusionbench",
                MMHAL_OURS_TEMP008_TOK03_METHOD: "mmhal_bench",
                POPE_RANDOM_OURS_VLLM_METHOD: "pope",
            }
            datasets = [frozen_method_dataset[args.method]]
        else:
            datasets = canonical_datasets(
                args.dataset, frozen=args.method == "baseline-frozen"
            )
        overrides = parse_overrides(args.manifest)
    except ValueError as error:
        parser.error(str(error))
    manifests = {
        name: overrides.get(name, DATASETS[name].manifest).expanduser().resolve()
        for name in datasets
    }

    requested_method = args.method
    method_preset: dict[str, Any] | None = None
    method_preset_path: Path | None = None
    pope_vllm_preset: dict[str, Any] | None = None

    if args.method == "baseline-frozen":
        if overrides or args.limit is not None:
            parser.error("baseline-frozen forbids manifest overrides and --limit")
        if not args.validate:
            parser.error("baseline-frozen is immutable; use --validate to audit it")
        try:
            verify_frozen(datasets)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        return

    if args.method == HALLUSION_OURS_TEMP010_METHOD:
        try:
            method_preset_path = HALLUSION_OURS_TEMP010_PRESET
            method_preset = verify_hallusion_ours_temp010_frozen(args, datasets)
            if args.validate:
                return
            apply_hallusion_ours_temp010_frozen(args, manifests, method_preset)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))

    if args.method == MMHAL_OURS_TEMP008_TOK03_METHOD:
        try:
            method_preset_path = MMHAL_OURS_TEMP008_TOK03_PRESET
            method_preset = verify_mmhal_ours_temp008_tok03_frozen(args, datasets)
            if args.validate:
                return
            apply_mmhal_ours_temp008_tok03_frozen(args, manifests, method_preset)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))

    if args.method == POPE_RANDOM_OURS_VLLM_METHOD:
        try:
            pope_vllm_preset = verify_pope_random_ours_vllm_frozen(args, datasets)
            manifests["pope"] = (
                PROJECT_ROOT / pope_vllm_preset["full_test"]["manifest"]["path"]
            ).resolve()
            if args.validate:
                return
            runtime = pope_vllm_preset["parameters"]["runtime"]
            frozen_environment = {
                "VLLM_USE_V1": "0",
                "VLLM_ATTENTION_BACKEND": "XFORMERS",
                "PIXELREASONER_MAX_MODEL_LEN": str(runtime["max_model_len"]),
                "PIXELREASONER_PROMPT_MAX_LEN": str(runtime["prompt_max_len"]),
                "PIXELREASONER_MAX_TOKENS_PER_TURN": str(
                    runtime["max_new_tokens_per_turn"]
                ),
                "PIXELREASONER_MAX_PIXELS": str(runtime["max_pixels"]),
                "PIXELREASONER_MAX_EXECUTED_TOOL_CALLS": str(
                    runtime["max_executed_tool_calls"]
                ),
                "PIXELREASONER_CONTEXT_STOP": str(runtime["context_stop"]),
            }
            os.environ.update(frozen_environment)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.num_shards < 0 or args.batch_size < 1:
        parser.error("--num-shards must be non-negative and --batch-size positive")
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("--temperature must be non-negative and --top-p must be in (0, 1]")
    if min(
        args.method_max_model_len,
        args.method_max_pixels,
        args.method_max_new_tokens,
        args.method_context_stop,
    ) < 1:
        parser.error("method context, image, generation, and stop budgets must be positive")
    if args.rollout_max_pixels is not None and args.rollout_max_pixels < 1:
        parser.error("--rollout-max-pixels must be positive")
    if args.attention_layer < 1:
        parser.error("--attention-layer must be positive")
    if not 1 <= args.controlled_tokens <= 32:
        parser.error("--controlled-tokens must be in [1, 32]")
    if args.validate:
        failed = False
        for name, path in manifests.items():
            try:
                rows, missing = validate_manifest(name, path)
                print(f"[{name}] rows={rows} missing_images={missing} manifest={path}")
                failed |= missing > 0
            except (OSError, ValueError) as error:
                print(f"[{name}] ERROR: {error}", file=sys.stderr)
                failed = True
        if failed:
            raise SystemExit(2)
        return

    if args.run and args.method in {"baseline", POPE_RANDOM_OURS_VLLM_METHOD} and not args.model_path.is_dir():
        parser.error(f"Pixel-Reasoner checkpoint is missing: {args.model_path}")
    if args.method == "ours":
        if args.start_server and args.method_base_url:
            parser.error("Choose --start-server or --method-base-url, not both")
        if not args.start_server and not args.method_base_url:
            parser.error("ours requires --start-server or --method-base-url")
        if args.start_server and not args.model_path.is_dir():
            parser.error(f"Pixel-Reasoner checkpoint is missing: {args.model_path}")
        if args.start_server and not args.method_server.is_file():
            parser.error(f"Our Method server is missing: {args.method_server}")

        os.environ["PIXELREASONER_MAX_MODEL_LEN"] = str(args.method_max_model_len)
        os.environ["PIXELREASONER_PROMPT_MAX_LEN"] = str(args.method_max_model_len)
        os.environ["PIXELREASONER_MAX_TOKENS_PER_TURN"] = str(
            args.method_max_new_tokens
        )
        os.environ["PIXELREASONER_CONTEXT_STOP"] = str(args.method_context_stop)
        if args.rollout_max_pixels is not None:
            for name in (
                "PIXELREASONER_MAX_PIXELS",
                "PIXELREASONER_ORIGINAL_MAX_PIXELS",
                "PIXELREASONER_CROP_MAX_PIXELS",
            ):
                os.environ[name] = str(args.rollout_max_pixels)

    output_dir = (args.output_dir / args.run_name).resolve()
    gpu_ids = [item.strip() for item in args.gpu_ids.split(",") if item.strip()]
    gpu_sharded_method = args.method in {"baseline", POPE_RANDOM_OURS_VLLM_METHOD}
    if gpu_sharded_method and not gpu_ids:
        parser.error(f"{args.method} requires at least one --gpu-ids entry")
    if args.method == POPE_RANDOM_OURS_VLLM_METHOD and len(gpu_ids) > 6:
        parser.error("The frozen POPE Random method permits at most six GPUs per host")
    num_shards = args.num_shards or (len(gpu_ids) if gpu_sharded_method else 1)
    if num_shards < 1:
        parser.error("resolved shard count must be positive")
    if args.shard_index is not None and not 0 <= args.shard_index < num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    if (
        args.method == POPE_RANDOM_OURS_VLLM_METHOD
        and args.shard_index is not None
        and not args.skip_finalize
    ):
        parser.error("A single frozen shard requires --skip-finalize")
    selected_shards = (
        [args.shard_index]
        if args.shard_index is not None
        else list(range(num_shards))
    )

    prepared: dict[str, Path] = {}
    for name, manifest in manifests.items():
        target = output_dir / "prepared_manifests" / f"{name}.json"
        prepared[name] = (
            manifest if args.method == POPE_RANDOM_OURS_VLLM_METHOD else target
        )
        if args.run and args.method != POPE_RANDOM_OURS_VLLM_METHOD:
            prepared[name] = materialize_manifest(
                name, manifest, output_dir, args.limit
            )

    base_url = args.method_base_url or f"http://127.0.0.1:{args.port}/v1"
    jobs: list[tuple[list[str], Path]] = []
    for name in datasets:
        dataset_output = output_dir / name
        for shard in selected_shards:
            if args.method == "baseline":
                command = [
                    str(args.python),
                    str(BASELINE_RUNNER),
                    "--dataset",
                    name,
                    "--manifest",
                    str(prepared[name]),
                    "--model-path",
                    str(args.model_path),
                    "--output-dir",
                    str(dataset_output),
                    "--num-shards",
                    str(num_shards),
                    "--shard-index",
                    str(shard),
                    "--batch-size",
                    str(args.batch_size),
                ]
            elif args.method == POPE_RANDOM_OURS_VLLM_METHOD:
                if pope_vllm_preset is None:
                    raise RuntimeError("Frozen POPE Random preset was not loaded")
                parameters = pope_vllm_preset["parameters"]
                runtime = parameters["runtime"]
                method = parameters["method"]
                command = [
                    str(args.server_python),
                    str(POPE_RANDOM_OURS_VLLM_RUNNER),
                    "--manifest",
                    str(prepared[name]),
                    "--output-dir",
                    str(dataset_output / "shards" / f"shard_{shard:02d}"),
                    "--model",
                    str(args.model_path),
                    "--num-shards",
                    str(num_shards),
                    "--shard-index",
                    str(shard),
                    "--attention-layer",
                    str(method["attention_layer_one_indexed"]),
                    "--strength",
                    str(method["intervention_strength"]),
                    "--max-model-len",
                    str(runtime["max_model_len"]),
                    "--max-pixels",
                    str(runtime["max_pixels"]),
                    "--max-new-tokens",
                    str(runtime["max_new_tokens_per_turn"]),
                ]
            else:
                command = [
                    str(args.python),
                    str(METHOD_RUNNER),
                    "--dataset",
                    name,
                    "--manifest",
                    str(prepared[name]),
                    "--output-dir",
                    str(dataset_output),
                    "--base-url",
                    base_url,
                    "--api-key",
                    args.method_api_key,
                    "--served-model",
                    args.served_model,
                    "--num-shards",
                    str(num_shards),
                    "--shard-index",
                    str(shard),
                    "--batch-size",
                    str(args.batch_size),
                    "--api-workers",
                    str(args.api_workers),
                    "--timeout-seconds",
                    str(args.timeout_seconds),
                    "--max-attempts",
                    str(args.max_attempts),
                    "--temperature",
                    str(args.temperature),
                    "--top-p",
                    str(args.top_p),
                    "--seed",
                    str(args.seed),
                ]
            jobs.append((command, dataset_output / "logs" / f"shard_{shard}.log"))

    server_command = method_server_command(args, output_dir) if args.start_server else None
    if args.dry_run:
        if server_command:
            print("[method server] " + " ".join(server_command))
        for command, log_path in jobs:
            print("[shard] " + " ".join(command) + f" > {log_path}")
        if not args.skip_finalize:
            for name in datasets:
                command = [
                    str(args.python),
                    str(FINALIZER),
                    "--dataset",
                    name,
                    "--manifest",
                    str(prepared[name]),
                    "--output-dir",
                    str(output_dir / name),
                ]
                print("[finalize] " + " ".join(command))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    invocation = {
        "schema_version": 1,
        "method": requested_method,
        "datasets": datasets,
        "source_manifests": {name: str(path) for name, path in manifests.items()},
        "prepared_manifests": {name: str(path) for name, path in prepared.items()},
        "model_path": str(args.model_path),
        "num_shards": num_shards,
        "selected_shards": selected_shards,
        "skip_finalize": args.skip_finalize,
        "batch_size": args.batch_size,
        "gpu_ids": gpu_ids,
        "server_command": server_command,
        "jobs": [command for command, _ in jobs],
    }
    if args.method == "ours":
        method_definition = (
            PROJECT_ROOT / "docs" / "algorithm.md"
        )
        invocation["our_method"] = {
            "name": "rave_greedy_fps_attention",
            "version": 1,
            "definition": str(method_definition),
            "definition_sha256": sha256_file(method_definition),
            "implementation": str(args.method_server.resolve()),
            "implementation_sha256": sha256_file(args.method_server),
            "implementation_extra_args": args.method_server_arg,
            "attention_layer_one_indexed": args.attention_layer,
            "all_attention_layers": args.all_attention_layers,
            "controlled_tokens_per_visual_return": args.controlled_tokens,
            "decoding": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "per_sample_seed_base": args.seed,
                "per_sample_seed_rule": "sha256(question_id:model_round) + seed_base",
            },
            "runtime_budget": {
                "max_model_len": args.method_max_model_len,
                "max_pixels": args.method_max_pixels,
                "max_new_tokens_per_turn": args.method_max_new_tokens,
                "context_stop": args.method_context_stop,
                "rollout_max_pixels": args.rollout_max_pixels,
            },
        }
        if method_preset is not None:
            if method_preset_path is None:
                raise RuntimeError("Frozen method preset path was not recorded")
            invocation["our_method"]["frozen_preset"] = {
                "path": str(method_preset_path.resolve()),
                "sha256": sha256_file(method_preset_path),
                "status": method_preset["status"],
                "selection_scope": method_preset["selection_scope"],
            }
    elif args.method == POPE_RANDOM_OURS_VLLM_METHOD:
        if pope_vllm_preset is None:
            raise RuntimeError("Frozen POPE Random preset was not loaded")
        invocation["our_method"] = {
            "name": pope_vllm_preset["parameters"]["method"]["name"],
            "frozen_preset": {
                "path": str(POPE_RANDOM_OURS_VLLM_PRESET.resolve()),
                "sha256": sha256_file(POPE_RANDOM_OURS_VLLM_PRESET),
                "status": pope_vllm_preset["status"],
                "selection_scope": pope_vllm_preset["selection_scope"],
            },
            "parameters": pope_vllm_preset["parameters"],
        }
    (output_dir / "invocation.json").write_text(
        json.dumps(invocation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    server: subprocess.Popen[str] | None = None
    server_handle: Any = None
    try:
        if server_command:
            log_path = output_dir / "method_server.log"
            server_handle = log_path.open("a", encoding="utf-8")
            server = subprocess.Popen(
                server_command,
                cwd=PROJECT_ROOT,
                stdout=server_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            wait_for_server(base_url, server, log_path)
        run_parallel_jobs(
            jobs,
            gpu_ids if gpu_sharded_method else [],
            len(gpu_ids) if gpu_sharded_method else num_shards,
        )
        if not args.skip_finalize:
            for name in datasets:
                if args.method == POPE_RANDOM_OURS_VLLM_METHOD:
                    if pope_vllm_preset is None:
                        raise RuntimeError("Frozen POPE Random preset was not loaded")
                    merge_vllm_hook_shards(
                        output_dir / name,
                        selected_shards,
                        pope_vllm_preset["full_test"]["manifest"]["rows"],
                    )
                command = [
                    str(args.python),
                    str(FINALIZER),
                    "--dataset",
                    name,
                    "--manifest",
                    str(prepared[name]),
                    "--output-dir",
                    str(output_dir / name),
                ]
                subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        if server_handle is not None:
            server_handle.close()
    print(f"Pixel-Reasoner evaluation complete: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
