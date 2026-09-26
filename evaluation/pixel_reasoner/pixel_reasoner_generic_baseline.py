#!/usr/bin/env python3
"""Run the frozen official Pixel-Reasoner VCoT loop on any canonical manifest."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.pixel_reasoner import pixel_reasoner_official_baseline as official


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    manifest = args.manifest.resolve()
    model_path = args.model_path.resolve()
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
        "model_index_sha256": official.MODEL_INDEX_SHA256,
        "official_source_commit": official.OFFICIAL_SOURCE_COMMIT,
        "method": "official_vcot_baseline",
        "intervention_enabled": False,
        "forced_tool_depth": False,
        "manifest": str(manifest),
        "manifest_sha256": official.manifest_sha256(all_rows),
        "full_manifest_size": len(all_rows),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "shard_size": len(shard_rows),
        "runtime": {
            "engine": "vLLM V0 0.8.2",
            "dtype": "bfloat16",
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens_per_turn": official.MAX_TOKENS_PER_TURN,
            "prompt_max_len": official.PROMPT_MAX_LEN,
            "max_model_len": official.MAX_MODEL_LEN,
            "min_pixels": official.MIN_PIXELS,
            "max_pixels": official.MAX_PIXELS,
            "original_min_pixels": official.ORIGINAL_MIN_PIXELS,
            "original_max_pixels": official.ORIGINAL_MAX_PIXELS,
            "crop_min_pixels": official.CROP_MIN_PIXELS,
            "crop_max_pixels": official.CROP_MAX_PIXELS,
            "max_image_count": official.MAX_IMAGE_COUNT,
            "max_executed_tool_calls": official.MAX_EXECUTED_TOOL_CALLS,
            "official_context_stop": official.OFFICIAL_CONTEXT_STOP,
            "gpu_memory_utilization": official.GPU_MEMORY_UTILIZATION,
            "engine_seed": official.ENGINE_SEED,
            "batch_size": args.batch_size,
            "prompt": "official Nous function-call tools + official VCoT",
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
        f"[{args.dataset} shard {args.shard_index}/{args.num_shards}] "
        f"pending={len(pending)}/{len(shard_rows)}",
        flush=True,
    )
    if pending:
        os.environ.setdefault("VLLM_USE_V1", "0")
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")
        processor = official.AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            min_pixels=official.MIN_PIXELS,
            max_pixels=official.MAX_PIXELS,
        )
        llm = official.LLM(
            model=str(model_path),
            tokenizer=str(model_path),
            trust_remote_code=True,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=official.GPU_MEMORY_UTILIZATION,
            max_model_len=official.MAX_MODEL_LEN,
            seed=official.ENGINE_SEED,
            enable_prefix_caching=False,
            mm_processor_kwargs={
                "min_pixels": official.MIN_PIXELS,
                "max_pixels": official.MAX_PIXELS,
            },
            limit_mm_per_prompt={"image": 25},
        )
        sampling = official.SamplingParams(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=official.MAX_TOKENS_PER_TURN,
            min_tokens=1,
            skip_special_tokens=False,
            include_stop_str_in_output=False,
            stop=["<|im_end|>", "<|eot_id|>", "<|endoftext|>"],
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
                    official.write_record(state)
            official.run_batch(llm, processor, sampling, states)
            print(
                f"[{min(start + args.batch_size, len(pending))}/{len(pending)}] "
                "records written",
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
