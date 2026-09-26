#!/usr/bin/env python3
"""Run Pixel-Reasoner's official visual-tool loop against a method endpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.pixel_reasoner import pixel_reasoner_official_baseline as official


def chat_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/v1"):
        return value + "/chat/completions"
    if value.endswith("/v1/chat/completions"):
        return value
    return value + "/v1/chat/completions"


def request_completion(
    state: official.SampleState,
    *,
    base_url: str,
    api_key: str,
    served_model: str,
    timeout: float,
    attempts: int,
    temperature: float,
    top_p: float,
    seed_base: int,
) -> tuple[str, int, int]:
    seed_material = f"{state.row['question_id']}:{state.model_rounds}".encode("utf-8")
    sample_seed = (seed_base + int(hashlib.sha256(seed_material).hexdigest()[:16], 16)) % (
        2**31
    )
    payload = {
        "model": served_model,
        "messages": state.messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": official.MAX_TOKENS_PER_TURN,
        "seed": sample_seed,
    }
    request = Request(
        chat_url(base_url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            return (
                str(content),
                int(usage.get("prompt_tokens", 0)),
                int(usage.get("completion_tokens", 0)),
            )
        except (HTTPError, URLError, TimeoutError, KeyError, ValueError) as error:
            last_error = error
            if attempt < attempts:
                time.sleep(min(2**attempt, 10))
    assert last_error is not None
    raise last_error


def write_method_record(state: official.SampleState, endpoint: dict[str, Any]) -> None:
    if state.record_path.is_file():
        return
    record = state.make_record()
    record.update(
        {
            "method": "rave_greedy_fps_attention",
            "intervention_enabled": True,
            "method_endpoint": endpoint,
        }
    )
    official.atomic_write_json(state.record_path, record)


def run_batch(
    states: list[official.SampleState],
    *,
    base_url: str,
    api_key: str,
    served_model: str,
    timeout: float,
    attempts: int,
    workers: int,
    temperature: float,
    top_p: float,
    seed_base: int,
) -> None:
    endpoint = {"base_url": base_url, "served_model": served_model}
    for _ in range(official.MAX_EXECUTED_TOOL_CALLS + 2):
        active = [state for state in states if not state.done]
        if not active:
            break

        def complete(state: official.SampleState) -> tuple[official.SampleState, Any, Exception | None]:
            try:
                result = request_completion(
                    state,
                    base_url=base_url,
                    api_key=api_key,
                    served_model=served_model,
                    timeout=timeout,
                    attempts=attempts,
                    temperature=temperature,
                    top_p=top_p,
                    seed_base=seed_base,
                )
                return state, result, None
            except Exception as error:
                return state, None, error

        with ThreadPoolExecutor(max_workers=min(workers, len(active))) as executor:
            completed = list(executor.map(complete, active))
        for state, result, error in completed:
            if error is not None:
                state.mark_technical_failure(error)
                continue
            response, prompt_tokens, output_tokens = result
            state.handle_response(response, prompt_tokens, output_tokens)

    for state in states:
        if not state.done:
            state.stop_reason = "rollout_round_limit"
            state.done = True
        write_method_record(state, endpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--served-model", default="pixel-reasoner-ours")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--api-workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    if args.api_workers < 1 or args.max_attempts < 1:
        raise ValueError("api-workers and max-attempts must be positive")
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        raise ValueError("temperature must be non-negative and top-p must be in (0, 1]")
    manifest = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = official.load_manifest(manifest)
    shard_rows = [
        row for row in all_rows
        if row["_manifest_index"] % args.num_shards == args.shard_index
    ]
    if args.limit is not None:
        shard_rows = shard_rows[: args.limit]
    config = {
        "schema_version": 1,
        "dataset": args.dataset,
        "model": "Pixel-Reasoner-7B",
        "model_repo": official.MODEL_REPO,
        "model_revision": official.MODEL_REVISION,
        "official_source_commit": official.OFFICIAL_SOURCE_COMMIT,
        "method": "rave_greedy_fps_attention",
        "intervention_enabled": True,
        "forced_tool_depth": False,
        "manifest": str(manifest),
        "manifest_sha256": official.manifest_sha256(all_rows),
        "full_manifest_size": len(all_rows),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "shard_size": len(shard_rows),
        "runtime": {
            "rollout": "official Pixel-Reasoner VCoT and crop loop",
            "prompt_profile": official.PROMPT_PROFILE,
            "endpoint": chat_url(args.base_url),
            "served_model": args.served_model,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "sampling_seed": "sha256(question_id:model_round) + seed_base",
            "sampling_seed_base": args.seed,
            "max_tokens_per_turn": official.MAX_TOKENS_PER_TURN,
            "max_model_len": official.MAX_MODEL_LEN,
            "min_pixels": official.MIN_PIXELS,
            "max_pixels": official.MAX_PIXELS,
            "original_min_pixels": official.ORIGINAL_MIN_PIXELS,
            "original_max_pixels": official.ORIGINAL_MAX_PIXELS,
            "crop_min_pixels": official.CROP_MIN_PIXELS,
            "crop_max_pixels": official.CROP_MAX_PIXELS,
            "max_executed_tool_calls": official.MAX_EXECUTED_TOOL_CALLS,
            "batch_size": args.batch_size,
            "api_workers": args.api_workers,
        },
    }
    official.atomic_write_json(
        output_dir / "shard_configs" / f"shard_{args.shard_index}.json", config
    )

    pending = [
        row for row in shard_rows
        if not official.completed_record(output_dir / "records" / f"{row['question_id']}.json")
    ]
    print(
        f"[{args.dataset} ours shard {args.shard_index}/{args.num_shards}] "
        f"pending={len(pending)}/{len(shard_rows)}",
        flush=True,
    )
    for start in range(0, len(pending), args.batch_size):
        states: list[official.SampleState] = []
        for row in pending[start : start + args.batch_size]:
            try:
                states.append(official.initial_state(row, args.dataset, output_dir))
            except Exception as error:
                state = official.SampleState(
                    row=row,
                    dataset=args.dataset,
                    output_dir=output_dir,
                    messages=[],
                    images=[],
                )
                state.mark_technical_failure(error)
                write_method_record(
                    state,
                    {"base_url": args.base_url, "served_model": args.served_model},
                )
        run_batch(
            states,
            base_url=args.base_url,
            api_key=args.api_key,
            served_model=args.served_model,
            timeout=args.timeout_seconds,
            attempts=args.max_attempts,
            workers=args.api_workers,
            temperature=args.temperature,
            top_p=args.top_p,
            seed_base=args.seed,
        )
        print(
            f"[{min(start + args.batch_size, len(pending))}/{len(pending)}] "
            "method records written",
            flush=True,
        )

    records = [
        json.loads(
            (output_dir / "records" / f"{row['question_id']}.json").read_text(
                encoding="utf-8"
            )
        )
        for row in shard_rows
        if official.completed_record(output_dir / "records" / f"{row['question_id']}.json")
    ]
    records.sort(key=lambda record: record["manifest_index"])
    official.atomic_write_jsonl(
        output_dir / "shard_results" / f"shard_{args.shard_index}.jsonl", records
    )
    status = {
        "dataset": args.dataset,
        "shard_index": args.shard_index,
        "expected": len(shard_rows),
        "completed": len(records),
        "technical_failures": sum(
            record["status"] == "technical_failure" for record in records
        ),
        "unparsed": sum(not record["answer_parse_valid"] for record in records),
    }
    official.atomic_write_json(
        output_dir / "shard_status" / f"shard_{args.shard_index}.json", status
    )
    print(json.dumps(status, ensure_ascii=False), flush=True)
    if len(records) != len(shard_rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
