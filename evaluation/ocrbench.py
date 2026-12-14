"""OCRBench transcription protocol shared by the three model adapters."""
from __future__ import annotations

import re

from .public_eval_support import extract_final_text


OCR_SUFFIX = (
    "Answer concisely with only the requested text. Preserve the original wording, "
    "language, units, percent signs, punctuation, and mathematical symbols exactly as shown."
)
DIRECT_PROMPT = (
    "Answer the question directly from the image. Return only the requested text, number, "
    "or mathematical expression, preserving the original language. Do not use tools or explain."
)


def question(text: str) -> str:
    if text.rstrip().endswith(OCR_SUFFIX):
        return text
    return text + "\n" + OCR_SUFFIX


def explicit_answer(backbone: str, record: dict) -> str:
    """Read only each agent's submitted answer, never the reference text."""
    if backbone == "deepeyesv2":
        return str(record.get("prediction") or "").strip() if record.get("answer_parse_valid") else ""
    if backbone == "pyvision":
        return extract_final_text(record.get("predicted_answer") or "")
    if backbone != "pixelreasoner":
        raise ValueError(f"Unknown backbone: {backbone}")
    if record.get("stop_reason") != "final_answer" or not record.get("answer_parse_valid"):
        return ""
    text = re.split(r"</think>", str(record.get("final_response") or ""), flags=re.I)[-1].strip()
    if re.search(r"<(?:think|code|tool_call)>", text, re.I):
        return ""
    final = extract_final_text(text)
    return "" if re.search(r"<(?:answer|/answer)>|\\boxed\{", final, re.I) else final


def direct_answer(text: str) -> str:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.I).strip()
    if re.search(r"<(?:think|code|tool_call)>", clean, re.I):
        return ""
    return extract_final_text(clean)
