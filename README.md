# RAVE

Official implementation of **RAVE**, an inference-time attention
reallocation method for reducing hallucinations in multi-step visual tool use.
RAVE recycles excessive attention from the latest visual-tool output and
redistributes it to semantically diverse, under-attended historical visual
tokens. It does not train or modify model weights and does not introduce extra
tool calls.

This repository contains the method implementation and evaluation launchers
used with Pixel-Reasoner-7B, DeepEyesV2-7B, and PyVision-Image-7B-RL. Model
weights, benchmark data, prompts licensed by benchmark providers, and generated
predictions are intentionally not included.

## Repository layout

```text
rave/
  server.py               RAVE OpenAI-compatible inference endpoint
  attention_backend.py    Qwen2.5-VL loading, token alignment, and SDPA hooks
evaluation/
  deepeyesv2.py            DeepEyesV2 evaluation launcher
  pixelreasoner.py         Pixel-Reasoner evaluation launcher
  pyvision.py              PyVision evaluation launcher
  pixel_reasoner/          Pixel-Reasoner rollout and scoring support
docs/algorithm.md          Implementation-level algorithm description
```

Experimental parameter-search scripts, ablations, caches, checkpoints,
benchmark files, logs, and result artifacts are excluded from this release.

## Environment

The paper experiments used Python 3.10, PyTorch 2.7.0+cu126, Transformers
4.54.0, CUDA 12.6, vLLM 0.9.1, and FlashAttention 2.7.4.post1. Create an
isolated environment and install the pinned dependencies:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

FlashAttention may require a second installation step on some systems:

```bash
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

Run the implementation self-test before loading a checkpoint:

```bash
python rave/server.py --self-test
```

## Checkpoints and upstream agents

Download checkpoints into `checkpoints/` or pass an explicit model path to the
launchers. The evaluated checkpoints are:

| Model | Checkpoint |
|---|---|
| Pixel-Reasoner-7B | `TIGER-Lab/PixelReasoner-RL-v1` |
| DeepEyesV2-7B | `honglyhly/DeepEyesV2_7B_1031` |
| PyVision-Image-7B-RL | `Agents-X/PyVision-Image-7B-RL` |

The DeepEyesV2 and PyVision launchers use their released agent implementations.
Clone the pinned upstream repositories without copying them into this repo:

```bash
mkdir -p third_party
git clone https://github.com/Visual-Agent/DeepEyesV2.git third_party/DeepEyesV2
git -C third_party/DeepEyesV2 checkout 62575437c2fa1201230145470631b02a4584b673

git clone https://github.com/agents-x-project/PyVision-RL.git third_party/PyVision-RL
git -C third_party/PyVision-RL checkout 62ca599d05ba81854afa39b435780785bcdf1b1a
```

The paths can instead be supplied through `DEEPEYES_ROOT`, `PYVISION_ROOT`,
and `RAVE_PYTHON_ENV`.

## Run the RAVE endpoint

The reference configuration uses decoder layer 14, all attention heads, a
32-token post-tool intervention window, and greedy budget 100:

```bash
python rave/server.py \
  --model checkpoints/PixelReasoner-RL-v1 \
  --attention-layer 14 \
  --controlled-tokens 32 \
  --greedy-budget 100 \
  --dtype bfloat16 \
  --host 127.0.0.1 \
  --port 8019 \
  --event-log outputs/rave_events.jsonl
```

The endpoint implements `/v1/models` and `/v1/chat/completions`. Use
`--disable-controller` for a matched endpoint baseline.

## Evaluation

Benchmark data are not redistributed. Prepare canonical JSON manifests under
`data/manifests/`, or override a path with the repeatable
`--manifest DATASET=/absolute/path.json` option.

```bash
# Pixel-Reasoner
python evaluation/pixelreasoner.py \
  --dataset hallusionbench \
  --manifest hallusionbench=/path/to/hallusionbench.json \
  --model-path checkpoints/PixelReasoner-RL-v1 \
  --method ours --start-server --run

# DeepEyesV2
python evaluation/deepeyesv2.py \
  --dataset hallusionbench \
  --manifest hallusionbench=/path/to/hallusionbench.json \
  --model checkpoints/DeepEyesV2-7B \
  --method ours --start-server --run

# PyVision
python evaluation/pyvision.py \
  --dataset hallusionbench \
  --manifest hallusionbench=/path/to/hallusionbench.json \
  --model checkpoints/PyVision-Image-7B-RL \
  --method ours --start-server --run
```

Use `--dry-run` to inspect commands and `--validate` to check a manifest before
launching inference. Outputs are written under `outputs/`, which is ignored by
Git.

## Data and artifact policy

Do not commit datasets, model weights, generated responses, evaluator outputs,
event logs, API credentials, or machine-specific paths. The included
`.gitignore` blocks the common forms of these artifacts.

## License

The RAVE code in this repository is released under the Apache License 2.0.
See `NOTICE` for upstream projects used by the evaluation launchers. Upstream
models, agents, and benchmarks remain under their respective licenses.

## Citation

Citation metadata will be added after the paper is publicly available.
