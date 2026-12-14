"""Single-GPU entry point shared by the three RAVE agents."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from . import answers, ocrbench


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("hallusionbench", "ocrbench")
# Served name, checkpoint folder, dtype, context, pixels, tokens per turn.
MODELS = {
    "deepeyesv2": ("DeepEyesV2-7B", "DeepEyesV2_7B_1031", "float16", 128000, 12845056, 20480),
    "pixelreasoner": ("pixel-reasoner-ours", "PixelReasoner-RL-v1", "bfloat16", 18192, 4014080, 2048),
    "pyvision": ("pyvision-rl", "PyVision-Image-7B-RL", "float16", 128000, 12845056, 16000),
}


def load_manifest(path: Path, dataset: str) -> list[dict]:
    """Resolve local files and attach the same question suffix for all backbones."""
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported benchmark: {dataset}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty JSON array")
    seen = set()
    for index, row in enumerate(data):
        qid = str(row.get("question_id", row.get("id", "")))
        if not qid or qid in seen or Path(qid).name != qid or qid in {".", ".."}:
            raise ValueError(f"Invalid or repeated question_id at row {index}")
        seen.add(qid)
        image = (path.parent / row.get("image_path", row.get("image", ""))).resolve()
        if not image.is_file():
            raise FileNotFoundError(f"Missing image at row {index}: {image}")
        text = row.get("text", row.get("question"))
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing text at row {index}")
        scoring = row.setdefault("scoring", {})
        kind = "ocrbench" if dataset == "ocrbench" else "yes_no"
        if scoring.setdefault("kind", kind) != kind:
            raise ValueError(f"Scoring policy does not match {dataset} at row {index}")
        label = row.get("label", row.get("answer"))
        if dataset == "ocrbench":
            text = ocrbench.question(text)
            refs = scoring.setdefault("answers", row.get("answers", label))
            if not isinstance(refs, list):
                refs = scoring["answers"] = [refs]
            if not refs or any(r is None or not str(r).strip() for r in refs):
                raise ValueError(f"Missing OCR references at row {index}")
            label = refs[0]
            category = row.get("category") or scoring.get("question_type") or row.get("question_type")
            scoring.setdefault("question_type", category)
            row["category"] = category or "unknown"
        elif str(label).strip().lower() not in {"yes", "no"}:
            raise ValueError(f"Expected yes/no label at row {index}")
        row.update(question_id=qid, image_path=str(image), text=text, label=str(label))
    return data


def parse_args(backbone):
    parser = argparse.ArgumentParser(description=f"Evaluate {backbone} + RAVE")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--manifest", help="JSON path, or DATASET=PATH")
    served, folder, *_ = MODELS[backbone]
    parser.add_argument("--model", "--model-path", type=Path, default=ROOT / "checkpoints" / folder)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--port", type=int, default=8019)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--attention-layer", type=int, default=14)
    parser.add_argument("--controlled-tokens", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, help="New directory for this run")
    parser.add_argument("--no-direct-fallback", action="store_true")
    if backbone == "deepeyesv2":
        parser.add_argument("--sandbox-url", default="http://127.0.0.1:18901/jupyter_sandbox")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.temperature < 0 or args.controlled_tokens < 1 or args.attention_layer < 1:
        parser.error("Invalid temperature, attention layer or window")
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    path = args.manifest or str(ROOT / "data" / "manifests" / (args.dataset + ".json"))
    args.manifest = Path(path.removeprefix(args.dataset + "=")).resolve()
    args.output_dir = (args.output_dir or ROOT / "outputs" / backbone / args.dataset).resolve()
    args.base_url = f"http://127.0.0.1:{args.port}"
    args.served_model = served
    args.backbone = backbone
    return args


def server_command(args):
    _, _, dtype, context, pixels, tokens = MODELS[args.backbone]
    protocol = "final-line" if (args.backbone, args.dataset) == ("deepeyesv2", "hallusionbench") else "released"
    return list(map(str, [
        sys.executable, ROOT / "rave/server.py", "--model", args.model.resolve(),
        "--served-model-name", args.served_model, "--host", "127.0.0.1", "--port", args.port,
        "--gpu", "0", "--seed", args.seed, "--attention-layer", args.attention_layer,
        "--controlled-tokens", args.controlled_tokens, "--greedy-budget", "all",
        "--dtype", dtype, "--max-model-len", context, "--max-pixels", pixels,
        "--max-new-tokens", tokens, "--answer-protocol", protocol,
        "--event-log", args.output_dir / "rave_events.jsonl",
    ]))


@contextmanager
def endpoint(args, cmd):
    http = build_opener(ProxyHandler({}))
    env = os.environ | {"CUDA_VISIBLE_DEVICES": args.gpu}
    with (args.output_dir / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("RAVE server stopped. See server.log")
                try:
                    with http.open(args.base_url + "/v1/models", timeout=3) as res:
                        if json.load(res)["data"][0]["id"] != args.served_model:
                            raise RuntimeError("Unexpected model on the requested port")
                    break
                except OSError:
                    time.sleep(2)
            else:
                raise TimeoutError("Waiting for RAVE server")
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


class SampleTimeout(BaseException):
    """Interrupt upstream agents that catch Exception inside the generation loop."""


def _timeout(*_):
    raise SampleTimeout()


def run(backbone, build_agent):
    args = parse_args(backbone)
    rows = load_manifest(args.manifest, args.dataset)
    print(f"{backbone}: {len(rows)} {args.dataset} questions")
    if args.validate:
        return
    cmd = server_command(args)
    if args.dry_run:
        print(f"CUDA_VISIBLE_DEVICES={args.gpu} " + shlex.join(cmd))
        return
    if not args.model.is_dir():
        raise FileNotFoundError(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "server": cmd, "n": len(rows),
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "ocr_instruction": ocrbench.OCR_SUFFIX if args.dataset == "ocrbench" else None}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
    for key in ("NO_PROXY", "no_proxy"):
        os.environ[key] = "localhost,127.0.0.1,::1"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    agent = build_agent(args)
    records = []
    with endpoint(args, cmd), (args.output_dir / "results.jsonl").open("x") as output:
        for index, row in enumerate(rows, 1):
            previous = signal.signal(signal.SIGALRM, _timeout)
            signal.alarm(600 if backbone == "pyvision" else 300)
            try:
                # No labels or scoring metadata cross the agent boundary.
                record = agent(row["question_id"], row["text"], row["image_path"])
            except (SampleTimeout, Exception) as exc:
                record = {"status": "technical_failure", "error": type(exc).__name__}
                print(f"Failed {row['question_id']}: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous)
            record["question_id"] = row["question_id"]
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            records.append(record)
            print(f"[{index}/{len(rows)}] {row['question_id']}", flush=True)
        answers.finalize(args.dataset, backbone, rows, records, args.output_dir,
                         base_url=args.base_url, model=args.served_model,
                         direct=not args.no_direct_fallback)
    if all(r.get("status") == "technical_failure" for r in records):
        raise RuntimeError("All rollouts failed; check the model and tool environment")
