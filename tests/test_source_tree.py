from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_python_sources_parse() -> None:
    for path in ROOT.rglob("*.py"):
        if ".venv" not in path.parts:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_release_contains_no_generated_artifacts() -> None:
    blocked = {".csv", ".jsonl", ".log", ".pt", ".pth", ".safetensors"}
    leaked = [path for path in ROOT.rglob("*") if path.is_file() and path.suffix in blocked]
    assert not leaked
