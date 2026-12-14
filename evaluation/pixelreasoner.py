#!/usr/bin/env python3
"""Pixel-Reasoner: native VCoT prompt, normalized crops and per-turn seeds."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.runner import run


OFFICIAL_VCOT = (
    "\n\nGuidelines: Understand the given visual information and the user query. "
    "Determine if it is beneficial to employ the given visual operations (tools). "
    "For a video, we can look closer by `select_frames`. For an image, we can look "
    "closer by `crop_image`. Reason with the visual information step by step, and "
    "put your final answer within \\boxed{}."
)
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

ORIGINAL_MIN_PIXELS = 256 * 28 * 28
ORIGINAL_MAX_PIXELS = 8_000 * 28 * 28
CROP_MIN_PIXELS = 256 * 28 * 28
CROP_MAX_PIXELS = 5_120 * 28 * 28
MAX_TOKENS_PER_TURN = 2_048
MAX_IMAGE_COUNT = 16
MAX_EXECUTED_TOOL_CALLS = 4
OFFICIAL_CONTEXT_STOP = 12 * 1_024 - 200


def to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.convert("RGB")


def resize_official(image: Image.Image, min_pixels: int, max_pixels: int) -> Image.Image:
    from qwen_vl_utils import smart_resize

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


def chat_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/v1"):
        return value + "/chat/completions"
    if value.endswith("/v1/chat/completions"):
        return value
    return value + "/v1/chat/completions"


def request_completion(
    state: SampleState,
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
        "max_tokens": MAX_TOKENS_PER_TURN,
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


def build_agent(args):
    def predict(qid, text, image_path):
        row = {"text": text, "question_id": qid, "image_path": image_path}
        state = initial_state(row, args.dataset, args.output_dir)
        while not state.done:
            state.handle_response(*request_completion(
                state, base_url=args.base_url, api_key="EMPTY", served_model=args.served_model,
                timeout=1800, attempts=3, temperature=args.temperature, top_p=1.0, seed_base=args.seed,
            ))
        return {
            "final_response": state.final_response,
            "answer_parse_valid": bool(state.final_response.strip()) and state.stop_reason == "final_answer",
            "stop_reason": state.stop_reason,
            "successful_visual_tool_calls": state.successful_tool_calls,
            "invalid_tool_calls": state.invalid_tool_calls,
            "messages": state.messages,
        }

    return predict


if __name__ == "__main__":
    run("pixelreasoner", build_agent)
