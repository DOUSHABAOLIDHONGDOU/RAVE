#!/usr/bin/env python3
"""PyVision-Image-7B-RL via the upstream PyVision-RL-Eval agent."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.public_eval_support import _braced_content
from evaluation.runner import ROOT, run


def boxes(response: str) -> list[str]:
    """Preserve nested braces, including OCR mathematical expressions."""
    text = response.replace("\x08ox", "\\box")
    return [value for match in re.finditer(r"\\boxed\{", text)
            if (value := _braced_content(text, match.group(), match.start())) is not None]


class ToolLimit(Exception):
    pass


def build_agent(args):
    from openai import OpenAI

    path = Path(os.environ.get("PYVISION_ROOT", ROOT / "third_party/PyVision-RL-Eval")).resolve()
    if (path / "evaluation/official_evaluator").is_dir():
        path = path / "evaluation/official_evaluator"
    template = path / "prompt_template/prompt_template_vis.json"
    if not template.is_file():
        raise FileNotFoundError(f"Set PYVISION_ROOT to the PyVision-RL-Eval checkout: {template}")
    sys.path.insert(0, str(path))
    from inference_engine.vis_inference_demo_gpt import PythonExecutor, evaluate_single_data

    class BoundedExecutor(PythonExecutor):
        calls = 0

        def batch_apply(self, codes, messages):
            if self.calls >= 10:
                raise ToolLimit()
            self.calls += 1
            return super().batch_apply(codes, messages)

    config = argparse.Namespace(
        prompt_template=str(template), prompt="vistool_with_img_info_v2",
        exe_code=True, wo_init_image=False, smart_resize_enable=False,
        max_tokens=16000, max_images=50, max_tool_calls=10,
        temperature=args.temperature, top_p=1.0, top_k=20, min_p=0.0, repetition_penalty=1.0,
        client_type="openai", api_name=args.served_model,
    )
    client = OpenAI(api_key="EMPTY", base_url=args.base_url + "/v1", max_retries=0)

    def predict(qid, text, image_path):
        executor = BoundedExecutor(timeout_length=300)
        try:
            messages, response = evaluate_single_data(
                config, {"question": text, "image_path_list": [image_path]}, client, executor
            )
        except ToolLimit:
            return {"predicted_answer": [], "final_response": "", "stop_reason": "tool_limit"}
        finally:
            if executor.persistent_worker is not None:
                executor.persistent_worker.terminate()
        if response is None:
            raise RuntimeError("PyVision returned no rollout")
        return {"predicted_answer": boxes(response), "final_response": response,
                "messages": messages, "tool_calls": executor.calls}

    return predict


if __name__ == "__main__":
    run("pyvision", build_agent)
