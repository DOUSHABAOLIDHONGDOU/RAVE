#!/usr/bin/env python3
"""Run PixelReasoner-RL-v1 on a sharded public MCQ manifest.

The rollout path mirrors the released Pixel-Reasoner VCoT evaluation: official
tool prompt, greedy vLLM decoding, normalized crops, and bounded multi-turn
tool execution. Records are written atomically so interrupted shards resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image
from qwen_vl_utils import smart_resize
from transformers import AutoProcessor
try:
    from vllm import LLM, SamplingParams
except ModuleNotFoundError:
    # Replay/endpoint runners reuse the official state and scoring helpers but
    # do not instantiate vLLM. Keep that lightweight path usable in the HF
    # method environment.
    LLM = Any  # type: ignore[misc,assignment]
    SamplingParams = Any  # type: ignore[misc,assignment]


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.public_eval_support import score_prediction  # noqa: E402


MODEL_REPO = "TIGER-Lab/PixelReasoner-RL-v1"
MODEL_REVISION = "173601899ac72cb9fc05ecd62c9a4871c027fedc"
MODEL_INDEX_SHA256 = "3067e9b0f35596ff3426a0d0ec8c982a51fa1e110c4fc30dcf3be9ea37409df6"
OFFICIAL_SOURCE_COMMIT = "a3a6c3a557a87d89ffaec825bd8c8d09b719fb97"

OFFICIAL_VCOT_SUFFIX = (
    "\n\nGuidelines: Understand the given visual information and the user query. "
    "Determine if it is beneficial to employ the given visual operations (tools). "
    "For a video, we can look closer by `select_frames`. For an image, we can look "
    "closer by `crop_image`. Reason with the visual information step by step, and "
    "put your final answer within \\boxed{}."
)
DEFAULT_BOX_TRIGGER = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)
PROMPT_PROFILE = os.getenv("PIXELREASONER_PROMPT_PROFILE", "official_vcot")
if PROMPT_PROFILE not in {
    "official_vcot",
    "legacy_guidelines",
    "empty_suffix",
    "default_box_trigger",
    "paper_box_trigger",
}:
    raise ValueError(f"Unsupported PIXELREASONER_PROMPT_PROFILE={PROMPT_PROFILE!r}")
OFFICIAL_VCOT = {
    "official_vcot": OFFICIAL_VCOT_SUFFIX,
    # Backward-compatible alias used by completed runs before the README audit.
    "legacy_guidelines": OFFICIAL_VCOT_SUFFIX,
    "empty_suffix": "",
    "default_box_trigger": DEFAULT_BOX_TRIGGER,
    # Backward-compatible alias retained for completed ablation runs.
    "paper_box_trigger": DEFAULT_BOX_TRIGGER,
}[PROMPT_PROFILE]
OFFICIAL_TOOL_PROMPT = r'''

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "crop_image_normalized", "description": "Zoom in on the image based on the bounding box coordinates. It is useful when the object or text in the image is too small to be seen.", "parameters": {"type": "object", "properties": {"bbox_2d": {"type": "array", "description": "coordinates for bounding box of the area you want to zoom in. Values should be within [0.0,1.0].", "items": {"type": "number"}}, "target_image": {"type": "number", "description": "The index of the image to crop. Index from 1 to the number of images. Choose 1 to operate on original image."}}, "required": ["bbox_2d", "target_image"]}}}
{"type": "function", "function": {"name": "select_frames", "description": "Select frames from a video.", "parameters": {"type": "object", "properties": {"target_frames": {"type": "array", "description": "List of frame indices to select from the video (no more than 8 frames in total).", "items": {"type": "integer", "description": "Frame index from 1 to 16."}}}, "required": ["target_frames"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>'''

def env_int(name: str, default: int) -> int:
    value = int(os.getenv(name, default))
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


MIN_PIXELS = env_int("PIXELREASONER_MIN_PIXELS", 512 * 28 * 28)
MAX_PIXELS = env_int("PIXELREASONER_MAX_PIXELS", 5_120 * 28 * 28)
ORIGINAL_MIN_PIXELS = env_int("PIXELREASONER_ORIGINAL_MIN_PIXELS", 256 * 28 * 28)
ORIGINAL_MAX_PIXELS = env_int("PIXELREASONER_ORIGINAL_MAX_PIXELS", 8_000 * 28 * 28)
CROP_MIN_PIXELS = env_int("PIXELREASONER_CROP_MIN_PIXELS", 256 * 28 * 28)
CROP_MAX_PIXELS = env_int("PIXELREASONER_CROP_MAX_PIXELS", 5_120 * 28 * 28)
MAX_MODEL_LEN = env_int("PIXELREASONER_MAX_MODEL_LEN", 18_192)
PROMPT_MAX_LEN = env_int("PIXELREASONER_PROMPT_MAX_LEN", 10_000)
MAX_TOKENS_PER_TURN = env_int("PIXELREASONER_MAX_TOKENS_PER_TURN", 2_048)
MAX_IMAGE_COUNT = env_int("PIXELREASONER_MAX_IMAGE_COUNT", 16)
MAX_EXECUTED_TOOL_CALLS = env_int("PIXELREASONER_MAX_EXECUTED_TOOL_CALLS", 4)
OFFICIAL_CONTEXT_STOP = env_int("PIXELREASONER_CONTEXT_STOP", 12 * 1_024 - 200)
ENGINE_SEED = 44
GPU_MEMORY_UTILIZATION = float(os.getenv("PIXELREASONER_GPU_MEMORY_UTILIZATION", "0.75"))
if not 0 < GPU_MEMORY_UTILIZATION <= 1:
    raise ValueError(
        "PIXELREASONER_GPU_MEMORY_UTILIZATION must be in (0, 1], "
        f"got {GPU_MEMORY_UTILIZATION}"
    )


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def manifest_sha256(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_image_path(manifest: Path, image_ref: str) -> Path:
    candidate = Path(image_ref).expanduser()
    if not candidate.is_absolute():
        return (manifest.parent / candidate).resolve()
    try:
        if candidate.is_file():
            return candidate
    except OSError:
        # Distributed manifests can contain an absolute path from a different
        # host whose prefix exists but is not traversable on this machine.
        pass
    parts = candidate.parts
    for index in range(len(parts) - 1):
        if parts[index : index + 2] == ("data", "eval_inputs"):
            relocated = PROJECT_ROOT.joinpath(*parts[index:])
            if relocated.is_file():
                return relocated
        if parts[index] == "official_sources":
            relocated = PROJECT_ROOT.joinpath(*parts[index:])
            if relocated.is_file():
                return relocated
    return candidate


def load_manifest(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list in {path}")
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        row = dict(item)
        row["question_id"] = str(row.get("question_id", row.get("id", "")))
        row["text"] = str(row.get("text", row.get("question", "")))
        row["label"] = str(row.get("label", row.get("answer", "")))
        row["image_path"] = str(resolve_image_path(path, str(row.get("image_path", row.get("image", "")))))
        row["_manifest_index"] = index
        if not row["question_id"] or not row["text"] or not row["image_path"]:
            raise ValueError(f"Manifest row {index} is missing an id, question, or image")
        rows.append(row)
    return rows


def to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.convert("RGB")


def resize_official(image: Image.Image, min_pixels: int, max_pixels: int) -> Image.Image:
    image = to_rgb(image)
    width, height = image.size
    resized_height, resized_width = smart_resize(
        height, width, factor=28, min_pixels=min_pixels, max_pixels=max_pixels
    )
    if (resized_width, resized_height) != image.size:
        image = image.resize((resized_width, resized_height))
    return image


def crop_image_normalized(image: Image.Image, bbox: list[float], padding: float = 0.1) -> Image.Image:
    if len(bbox) != 4:
        raise ValueError("bbox_2d must contain four coordinates")
    width, height = image.size
    if all(float(value) < 1 for value in bbox):
        normalized = (bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding)
    else:
        normalized = (
            bbox[0] / width - padding,
            bbox[1] / height - padding,
            bbox[2] / width + padding,
            bbox[3] / height + padding,
        )
    x1, y1, x2, y2 = (min(max(0.0, float(value)), 1.0) for value in normalized)
    crop = image.crop((x1 * width, y1 * height, x2 * width, y2 * height))
    if crop.width <= 28 or crop.height <= 28:
        raise ValueError(f"Cropped image is too small: {crop.width}x{crop.height}")
    return crop


def ends_with_tool_call(response: str) -> bool:
    marker = "</tool_call>"
    tail = response[-len(marker) - 10 :] if len(response) > len(marker) + 10 else response
    return tail.endswith(marker)


def parse_last_tool(response: str) -> dict[str, Any]:
    return json.loads(response.split("<tool_call>")[-1].split("</tool_call>")[0])


def sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean = json.loads(json.dumps(messages, ensure_ascii=False, default=str))
    for message in clean:
        for item in message.get("content", []):
            if item.get("type") == "image":
                item["image"] = str(item.get("image", ""))
    return clean


@dataclass
class SampleState:
    row: dict[str, Any]
    dataset: str
    output_dir: Path
    messages: list[dict[str, Any]]
    images: list[Image.Image]
    started: float = field(default_factory=time.monotonic)
    attempted_tool_calls: int = 0
    successful_tool_calls: int = 0
    invalid_tool_calls: int = 0
    model_rounds: int = 0
    prompt_tokens_last_round: int = 0
    generated_tokens: int = 0
    final_response: str = ""
    stop_reason: str = ""
    observation_paths: list[str] = field(default_factory=list)
    done: bool = False
    technical_error: str | None = None

    @property
    def record_path(self) -> Path:
        return self.output_dir / "records" / f"{self.row['question_id']}.json"

    def add_assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})

    def add_user_error(self, error: Exception) -> None:
        self.messages.append(
            {"role": "user", "content": [{"type": "text", "text": f"\nExecution error:\n{error}\n"}]}
        )

    def execute_crop(self, arguments: dict[str, Any], response: str) -> None:
        target = int(arguments["target_image"])
        if target < 1 or target > len(self.images):
            raise ValueError(
                "Execution Error: Incorrect `target_image` argument in "
                f"`crop_image_normalized`; valid range is [1,{len(self.images)}]."
            )
        raw_crop = crop_image_normalized(self.images[target - 1], list(arguments["bbox_2d"]))
        crop = resize_official(raw_crop, CROP_MIN_PIXELS, CROP_MAX_PIXELS)
        call_number = self.successful_tool_calls + 1
        relative_path = Path("observations") / self.row["question_id"] / f"call_{call_number:02d}.jpg"
        full_path = self.output_dir / relative_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(full_path, format="JPEG", quality=95)
        self.add_assistant(response)
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"\nHere is the cropped image (Image Size: {crop.width}x{crop.height}):"},
                    {"type": "image", "image": str(full_path)},
                ],
            }
        )
        self.images.append(crop)
        self.observation_paths.append(str(relative_path))
        self.successful_tool_calls += 1

    def handle_response(self, response: str, prompt_tokens: int, output_tokens: int) -> None:
        self.model_rounds += 1
        self.prompt_tokens_last_round = prompt_tokens
        self.generated_tokens += output_tokens
        self.final_response = response
        if not ends_with_tool_call(response):
            self.add_assistant(response)
            self.stop_reason = "final_answer"
            self.done = True
            return

        self.attempted_tool_calls += 1
        force_terminate = (
            self.attempted_tool_calls > MAX_EXECUTED_TOOL_CALLS
            or len(self.images) > MAX_IMAGE_COUNT
            or prompt_tokens + output_tokens > OFFICIAL_CONTEXT_STOP
        )
        if force_terminate:
            self.add_assistant(response)
            self.stop_reason = "official_tool_or_context_limit"
            self.done = True
            return

        try:
            tool = parse_last_tool(response)
            name = tool["name"]
            if name == "select_frames":
                raise ValueError(
                    "Execution Error: You attempted to `select_frames` from image not video. "
                    "Use `crop_image_normalized` instead."
                )
            if name != "crop_image_normalized":
                raise ValueError(f"Execution Error: Unsupported operation `{name}`")
            self.execute_crop(tool["arguments"], response)
        except Exception as error:
            self.invalid_tool_calls += 1
            self.add_assistant(response)
            self.add_user_error(error)

    def mark_technical_failure(self, error: Exception) -> None:
        self.technical_error = f"{type(error).__name__}: {error}"
        self.stop_reason = "technical_failure"
        self.done = True

    def make_record(self) -> dict[str, Any]:
        scored = score_prediction(self.row, self.final_response if not self.technical_error else "")
        return {
            "schema_version": 1,
            "model": "Pixel-Reasoner-7B",
            "model_repo": MODEL_REPO,
            "method": "official_vcot_baseline",
            "dataset": self.dataset,
            "question_id": self.row["question_id"],
            "source_id": self.row.get("source_id"),
            "manifest_index": self.row["_manifest_index"],
            "category": self.row.get("category", "unknown"),
            "question": self.row["text"],
            "gold": self.row["label"],
            "scoring": self.row.get("scoring", {}),
            "metadata": self.row.get("metadata", {}),
            "predicted_answer": scored["normalized_prediction"],
            "answer_parse_valid": bool(scored["normalized_prediction"]),
            "correct": scored["correct"],
            "status": "technical_failure" if self.technical_error else "ok",
            "stop_reason": self.stop_reason,
            "attempted_tool_calls": self.attempted_tool_calls,
            "successful_visual_tool_calls": self.successful_tool_calls,
            "invalid_tool_calls": self.invalid_tool_calls,
            "model_rounds": self.model_rounds,
            "prompt_tokens_last_round": self.prompt_tokens_last_round,
            "generated_tokens": self.generated_tokens,
            "final_response": self.final_response,
            "observation_paths": self.observation_paths,
            "messages": sanitize_messages(self.messages),
            "runtime_seconds": round(time.monotonic() - self.started, 3),
            "error": self.technical_error,
        }


def initial_state(row: dict[str, Any], dataset: str, output_dir: Path) -> SampleState:
    image = resize_official(Image.open(row["image_path"]), ORIGINAL_MIN_PIXELS, ORIGINAL_MAX_PIXELS)
    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are a helpful assistant."},
                {"type": "text", "text": OFFICIAL_TOOL_PROMPT},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": row["image_path"],
                    "min_pixels": ORIGINAL_MIN_PIXELS,
                    "max_pixels": ORIGINAL_MAX_PIXELS,
                },
                {"type": "text", "text": row["text"] + OFFICIAL_VCOT},
            ],
        },
    ]
    return SampleState(row=row, dataset=dataset, output_dir=output_dir, messages=messages, images=[image])


def render_prompt(processor: Any, state: SampleState) -> str:
    return processor.apply_chat_template(state.messages, tokenize=False, add_generation_prompt=True)


def generate_resilient(
    llm: LLM,
    sampling: SamplingParams,
    processor: Any,
    states: list[SampleState],
) -> list[tuple[SampleState, Any | None, Exception | None]]:
    if not states:
        return []
    requests = [
        {"prompt": render_prompt(processor, state), "multi_modal_data": {"image": state.images}}
        for state in states
    ]
    try:
        outputs = llm.generate(requests, sampling, use_tqdm=False)
        return [(state, output, None) for state, output in zip(states, outputs)]
    except Exception as error:
        if len(states) == 1:
            return [(states[0], None, error)]
        midpoint = len(states) // 2
        return generate_resilient(llm, sampling, processor, states[:midpoint]) + generate_resilient(
            llm, sampling, processor, states[midpoint:]
        )


def write_record(state: SampleState) -> None:
    if not state.record_path.is_file():
        atomic_write_json(state.record_path, state.make_record())


def run_batch(llm: LLM, processor: Any, sampling: SamplingParams, states: list[SampleState]) -> None:
    for _ in range(MAX_EXECUTED_TOOL_CALLS + 2):
        active = [state for state in states if not state.done]
        if not active:
            break
        for state, output, error in generate_resilient(llm, sampling, processor, active):
            if error is not None:
                state.mark_technical_failure(error)
                continue
            generated = output.outputs[0]
            state.handle_response(
                generated.text,
                len(output.prompt_token_ids),
                len(generated.token_ids),
            )
    for state in states:
        if not state.done:
            state.stop_reason = "rollout_round_limit"
            state.done = True
        write_record(state)


def completed_record(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return bool(record.get("question_id") and record.get("status"))
    except (OSError, json.JSONDecodeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("mmevalpro", "cvbench", "ocrbench", "hallusionbench", "vstar"),
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=2)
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
    all_rows = load_manifest(manifest)
    shard_rows = [row for row in all_rows if row["_manifest_index"] % args.num_shards == args.shard_index]
    if args.limit is not None:
        shard_rows = shard_rows[: args.limit]

    config = {
        "schema_version": 1,
        "dataset": args.dataset,
        "model": "Pixel-Reasoner-7B",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "model_index_sha256": MODEL_INDEX_SHA256,
        "official_source_commit": OFFICIAL_SOURCE_COMMIT,
        "method": "official_vcot_baseline",
        "intervention_enabled": False,
        "forced_tool_depth": False,
        "manifest": str(manifest),
        "manifest_sha256": manifest_sha256(all_rows),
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
            "max_tokens_per_turn": MAX_TOKENS_PER_TURN,
            "prompt_max_len": PROMPT_MAX_LEN,
            "max_model_len": MAX_MODEL_LEN,
            "min_pixels": MIN_PIXELS,
            "max_pixels": MAX_PIXELS,
            "original_min_pixels": ORIGINAL_MIN_PIXELS,
            "original_max_pixels": ORIGINAL_MAX_PIXELS,
            "crop_min_pixels": CROP_MIN_PIXELS,
            "crop_max_pixels": CROP_MAX_PIXELS,
            "max_image_count": MAX_IMAGE_COUNT,
            "max_executed_tool_calls": MAX_EXECUTED_TOOL_CALLS,
            "official_context_stop": OFFICIAL_CONTEXT_STOP,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "engine_seed": ENGINE_SEED,
            "batch_size": args.batch_size,
            "prompt": "official Nous function-call tools + official VCoT",
            "prompt_profile": PROMPT_PROFILE,
        },
    }
    atomic_write_json(output_dir / "shard_configs" / f"shard_{args.shard_index}.json", config)

    pending = [row for row in shard_rows if not completed_record(output_dir / "records" / f"{row['question_id']}.json")]
    print(
        f"[{args.dataset} shard {args.shard_index}/{args.num_shards}] pending={len(pending)}/{len(shard_rows)}",
        flush=True,
    )
    if pending:
        os.environ.setdefault("VLLM_USE_V1", "0")
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")
        processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
        )
        llm = LLM(
            model=str(model_path),
            tokenizer=str(model_path),
            trust_remote_code=True,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            max_model_len=MAX_MODEL_LEN,
            seed=ENGINE_SEED,
            enable_prefix_caching=False,
            mm_processor_kwargs={
                "use_fast": False,
                "min_pixels": MIN_PIXELS,
                "max_pixels": MAX_PIXELS,
            },
            limit_mm_per_prompt={"image": MAX_EXECUTED_TOOL_CALLS + 1},
        )
        sampling = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=MAX_TOKENS_PER_TURN,
            min_tokens=1,
            skip_special_tokens=False,
            include_stop_str_in_output=False,
            stop=["<|im_end|>", "<|eot_id|>", "<|endoftext|>"],
        )
        for start in range(0, len(pending), args.batch_size):
            states: list[SampleState] = []
            for row in pending[start : start + args.batch_size]:
                try:
                    states.append(initial_state(row, args.dataset, output_dir))
                except Exception as error:
                    empty = SampleState(
                        row=row,
                        dataset=args.dataset,
                        output_dir=output_dir,
                        messages=[],
                        images=[],
                    )
                    empty.mark_technical_failure(error)
                    write_record(empty)
            run_batch(llm, processor, sampling, states)
            print(f"[{min(start + args.batch_size, len(pending))}/{len(pending)}] records written", flush=True)

    records = [
        json.loads((output_dir / "records" / f"{row['question_id']}.json").read_text(encoding="utf-8"))
        for row in shard_rows
        if completed_record(output_dir / "records" / f"{row['question_id']}.json")
    ]
    records.sort(key=lambda record: record["manifest_index"])
    atomic_write_jsonl(output_dir / "shard_results" / f"shard_{args.shard_index}.jsonl", records)
    status = {
        "dataset": args.dataset,
        "shard_index": args.shard_index,
        "expected": len(shard_rows),
        "completed": len(records),
        "technical_failures": sum(record["status"] == "technical_failure" for record in records),
        "unparsed": sum(not record["answer_parse_valid"] for record in records),
    }
    atomic_write_json(output_dir / "shard_status" / f"shard_{args.shard_index}.json", status)
    print(json.dumps(status, ensure_ascii=False), flush=True)
    if len(records) != len(shard_rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
