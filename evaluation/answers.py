"""First-pass scoring and a single, same-checkpoint direct answer for missing finals."""
from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

from . import ocrbench
from .public_eval_support import hallusionbench_official_style_score, ocrbench_score, score_rollout_records


INSTRUCTION = "Answer the question using the image. Reply with only Yes or No. Do not use tools."
CHOICES = ("Yes", "No")


def _binary(value: Any) -> str:
    match = re.fullmatch(r"\s*(yes|no)\s*[.!]?\s*", str(value), re.IGNORECASE)
    return match.group(1).lower() if match else ""


def explicit_answer(backbone: str, record: dict) -> str:
    """Do not recover a label by searching for the last yes/no in a trajectory."""
    if record.get("answer_parse_valid") is False:
        return ""
    if backbone == "deepeyesv2":
        # The adapter already isolates the final answer from code and thinking.
        return _binary(record.get("prediction"))
    text = str(record.get("final_response", ""))
    if backbone == "pyvision":
        boxes = record.get("predicted_answer") or []
        if isinstance(boxes, str):
            boxes = [boxes]
    elif backbone == "pixelreasoner":
        # Pixel's normalized prediction can come from free text. Check the box.
        boxes = re.findall(r"\\boxed\s*\{([^{}]*)\}", text)
    else:
        raise ValueError(f"Unknown HallusionBench backbone: {backbone}")
    if not boxes:
        return _binary(text)
    answers = {_binary(re.sub(r"\\text\{([^{}]+)\}", r"\1", box)) for box in boxes}
    return answers.pop() if len(answers) == 1 else ""


def request_direct(
    question: str, image_path: Path, *, base_url: str, model: str, ocr: bool = False
) -> dict:
    """Start a fresh turn with the original image and question only."""
    instruction = ocrbench.DIRECT_PROMPT if ocr else INSTRUCTION
    mime = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        {"type": "text", "text": f"{question.strip()}\n{instruction}"},
    ]
    payload = {
        "model": model, "messages": [{"role": "user", "content": content}],
        "temperature": 0.0, "max_tokens": 256 if ocr else 1,
    }
    if not ocr:
        payload["forced_choices"] = CHOICES
    url = base_url.rstrip("/").removesuffix("/chat/completions").removesuffix("/v1")
    request = Request(
        url + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=180) as response:
        body = json.load(response)
    token = body["choices"][0]["message"]["content"]
    return {"token": token, "probabilities": body.get("forced_choice_probabilities"),
            "response_id": body.get("id")}


def score(dataset: str, rows: list[dict], decisions: list[dict], target: Path,
          *, backbone: str, model: str, direct: bool) -> dict:
    scored, metrics = score_rollout_records(rows, decisions, lambda r: r["answer"])
    for result, decision in zip(scored, decisions, strict=True):
        result.update(decision)
    attempts = [r for r in scored if r["direct"] is not None]
    metrics.update({
        "protocol": dataset + ("_direct_v1" if direct else "_first_v1"),
        "backbone": backbone, "model": model,
        "first_pass_correct": sum(bool(r["first_answer"]) and r["correct"] for r in scored),
        "direct_attempted": len(attempts),
        "direct_answered": sum(bool(r["answer"]) for r in attempts),
        "direct_correct": sum(r["correct"] for r in attempts),
        "technical_failures": sum(r["technical_failure"] for r in scored),
        "unparsed": sum(not r["answer"] for r in scored),
    })
    if direct:
        metrics["instruction"] = ocrbench.DIRECT_PROMPT if dataset == "ocrbench" else INSTRUCTION
        metrics["temperature"] = 0.0
    if dataset == "ocrbench":
        metrics["official_aggregate"] = ocrbench_score(scored)
    else:
        fields = {"category", "subcategory", "visual_input", "set_id", "figure_id", "question_id"}
        if all(fields <= r["metadata"].keys() for r in scored):
            metrics["official_aggregate"] = hallusionbench_official_style_score(scored)
    target.mkdir(exist_ok=True, parents=True)
    for filename, data in (("scored_results.json", scored), ("metrics.json", metrics)):
        (target / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(f"[{metrics['protocol']}] {metrics['correct']}/{len(scored)}, "
          f"direct={len(attempts)}, unresolved={metrics['unparsed']}; {target}", flush=True)
    return metrics


def finalize(dataset: str, backbone: str, manifest: list[dict], records: list[dict],
             dataset_dir: Path, *, base_url: str, model: str, direct: bool = True) -> dict:
    by_id = {str(r.get("question_id", r.get("id"))): r for r in records}
    ids = {str(row["question_id"]) for row in manifest}
    if not ids or len(by_id) != len(records) or len(ids) != len(manifest) or by_id.keys() != ids:
        raise ValueError("Expected exactly one rollout for each manifest ID")
    is_ocr = dataset == "ocrbench"
    parse = ocrbench.explicit_answer if is_ocr else explicit_answer
    decisions = []
    for row in manifest:
        qid = str(row["question_id"])
        record = by_id[qid]
        failed = bool(record.get("skipped") or record.get("error") or
                      record.get("status") == "technical_failure")
        first = "" if failed else parse(backbone, record)
        decisions.append({"question_id": qid, "first_answer": first, "answer": first,
                          "direct": None, "technical_failure": failed})

    metrics = score(dataset, manifest, decisions, dataset_dir, backbone=backbone, model=model, direct=False)
    if not direct:
        return metrics
    for row, decision in zip(manifest, decisions, strict=True):
        if decision["first_answer"] or decision["technical_failure"]:
            continue
        try:
            reply = request_direct(row["text"], Path(row["image_path"]), base_url=base_url,
                                   model=model, ocr=is_ocr)
            decision["direct"] = reply
            decision["answer"] = (ocrbench.direct_answer(reply["token"]) if is_ocr
                                  else _binary(reply["token"]))
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            decision["direct"] = {"error": type(exc).__name__}
    return score(dataset, manifest, decisions, dataset_dir / "direct_answer",
                 backbone=backbone, model=model, direct=True)
