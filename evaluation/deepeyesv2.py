#!/usr/bin/env python3
"""DeepEyesV2's released tool loop with task-specific final-answer protocols."""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.public_eval_support import normalize_yes_no
from evaluation.runner import ROOT, run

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
FINAL_ANSWER_REGEX = r"(?im)^[ \t]*Final answer:[ \t]*([^\r\n]+?)[ \t]*$"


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


def released_ocr_answer(trace: Any) -> str:
    """The released agent falls back to the full turn when answer tags are missing."""
    if not isinstance(trace, list):
        return ""
    last = next(
        (message_text(m) for m in reversed(trace)
         if isinstance(m, dict) and m.get("role") == "assistant"),
        "",
    )
    visible = re.sub(r"<(think|code)>.*?</\1>", "", last, flags=re.S | re.I)
    if re.search(r"<(?:think|code)>", visible, re.I):
        return ""
    answers = re.findall(r"<answer>(.*?)</answer>", visible, flags=re.S | re.I)
    return answers[0].strip() if len(answers) == 1 else ""


def sandbox_image_init_code(image_path: str) -> str:
    """Initialize the sandbox's image_1 even when it has no host filesystem mount."""
    encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    return (
        "from PIL import Image\n"
        "import base64\n"
        "from io import BytesIO\n"
        f"image_1 = Image.open(BytesIO(base64.b64decode({encoded!r}))).convert('RGB')\n"
    )


def load_api(checkout: Path, cache: Path):
    """Import just the pinned API (not VLMEvalKit's full model/dataset registry)."""
    kit = checkout / "evaluation" / "VLMEvalKit" / "vlmeval"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        pkg = Path(temp) / "_rave_deepeyes"
        api = pkg / "api"
        api.mkdir(parents=True)
        (pkg / "smp").symlink_to(kit / "smp", target_is_directory=True)
        for name in ("vllm_api.py", "base.py", "prompt.py"):
            (api / name).symlink_to(kit / "api" / name)
        # The pinned release creates its hardcoded resize folder at import time.
        # Redirect only that path in a temporary copy, never in the checkout.
        utils = (kit / "api" / "agent_utils.py").read_text(encoding="utf-8")
        utils = re.sub(r"(?m)^RESIZE_PATH = .*\r?$", lambda _: f"RESIZE_PATH = {str(cache)!r}", utils)
        (api / "agent_utils.py").write_text(utils, encoding="utf-8")
        sys.path.insert(0, temp)
        try:
            mod = importlib.import_module("_rave_deepeyes.api.vllm_api")
            tools = importlib.import_module("_rave_deepeyes.api.agent_utils")
        finally:
            sys.path.remove(temp)

    def resize(image_path):
        from PIL import Image

        source = Path(image_path)
        target = cache / (hashlib.sha256(str(source).encode()).hexdigest() + source.suffix)
        if not target.exists():
            with Image.open(source) as image:
                tools.maybe_resize_image_v2(image).save(target)
        return str(target)

    mod.replace_image_path_resize = resize
    mod.return_init_code = sandbox_image_init_code
    return mod


def parse_answer(dataset, trace):
    if dataset == "ocrbench":
        return released_ocr_answer(trace)
    return normalize_yes_no(explicit_final_from_trace(trace))


def build_agent(args):
    checkout = Path(os.environ.get("DEEPEYES_ROOT", ROOT / "third_party/DeepEyesV2")).resolve()
    os.environ["CODE_SERVER_BASE"] = args.sandbox_url
    api = load_api(checkout, args.output_dir / "resized_images")
    # Never apply the binary-task instructions or normalizer to an OCR address.
    if not hasattr(api, "_rave_released_config"):
        api._rave_released_config = copy.deepcopy(api.AGENT_CONFIG)
    api.AGENT_CONFIG.clear()
    api.AGENT_CONFIG.update(copy.deepcopy(api._rave_released_config))
    if args.dataset == "hallusionbench":
        api.AGENT_CONFIG.update(user_template=FINAL_ANSWER_PROMPT, fallback_text=FINAL_ANSWER_FALLBACK,
                                answer_regex=FINAL_ANSWER_REGEX, answer_prefix="Final answer:", answer_suffix="")

    def predict(qid, text, image_path):
        agent = api.VLLMAPI(model=args.served_model, api_base=args.base_url, agent_try=10,
                            max_tokens=20480, temperature=args.temperature, timeout=120,
                            retry=1, wait=0, verbose=False, key="")
        agent.set_inference_mode("agent")
        result = agent.generate([
            {"type": "image", "value": image_path}, {"type": "text", "value": text}
        ])
        if not isinstance(result, dict) or not isinstance(result.get("raw_response"), list):
            raise RuntimeError("DeepEyesV2 did not return an agent trace")
        trace = result["raw_response"]
        prediction = parse_answer(args.dataset, trace)
        return {"id": qid, "prediction": prediction, "answer_parse_valid": bool(prediction),
                "answer_protocol": RELEASED_ANSWER_PROTOCOL if args.dataset == "ocrbench" else ANSWER_PROTOCOL,
                "agent_trace": trace}

    return predict


if __name__ == "__main__":
    run("deepeyesv2", build_agent)
