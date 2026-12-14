# RAVE

RAVE is an inference-time method for multi-step visual reasoning. After a
visual tool returns an image, it reallocates excess attention from the latest
observation to diverse, under-attended tokens from earlier images. It does not
change the model weights or require extra visual tool calls.

This release evaluates **Pixel-Reasoner-7B**, **DeepEyesV2-7B** and
**PyVision-Image-7B** on **HallusionBench** and **OCRBench**. It includes the
[attention controller](rave/server.py), [algorithm notes](docs/algorithm.md),
the three agents' adapters and the scoring code. We do not redistribute
datasets, model weights, generated predictions, logs or experimental results.

## Setup

Use Linux, Python 3.10 and a CUDA-capable GPU. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python rave/server.py --self-test
python -m unittest discover -s tests
```

The RAVE endpoint uses PyTorch SDPA. PyVision imports vLLM even in API mode.
The experiment environment also had FlashAttention 2.7.4.post1 installed;
the RAVE endpoint does not require a separate FlashAttention build.

Place weights under `checkpoints/` using the folder names below, or supply
`--model /path/to/checkpoint` to any adapter.

| Adapter | Checkpoint | Default folder |
|---|---|---|
| `pixelreasoner` | `TIGER-Lab/PixelReasoner-RL-v1` | `PixelReasoner-RL-v1` |
| `deepeyesv2` | `honglyhly/DeepEyesV2_7B_1031` | `DeepEyesV2_7B_1031` |
| `pyvision` | `Agents-X/PyVision-Image-7B-RL` | `PyVision-Image-7B-RL` |

Pixel-Reasoner uses the included crop loop. For the other two adapters, use
the pinned agent sources below. PyVision needs the **evaluation repository**.

```bash
mkdir -p third_party
git clone https://github.com/Visual-Agent/DeepEyesV2.git third_party/DeepEyesV2
git -C third_party/DeepEyesV2 checkout 62575437c2fa1201230145470631b02a4584b673
git clone https://github.com/agents-x-project/PyVision-RL-Eval.git third_party/PyVision-RL-Eval
git -C third_party/PyVision-RL-Eval checkout 9a756943702fb4b4b2cc7548f81a1e162a99d569
```

Alternatively set `DEEPEYES_ROOT` and `PYVISION_ROOT` to those checkouts.
DeepEyesV2 needs the upstream [Jupyter sandbox](https://github.com/Visual-Agent/DeepEyesV2#code-sandbox).
Run it separately and set `--sandbox-url` if it does not listen on
`http://127.0.0.1:18901/jupyter_sandbox`. The adapter initializes the sandbox
with image bytes. PyVision uses its own Python executor. Run tool-enabled
evaluation in an isolated environment without credentials or access to
private files; generated code is untrusted.

## Input manifests

Use a JSON array per benchmark under `data/manifests/`. Image paths can be
absolute or relative to the manifest. Each row needs a unique `question_id`,
`image_path`, `text` and `label`. Keep the same IDs, order and inputs for all
three models. Reference labels are used for scoring only.

- **HallusionBench**: use `hallusionbench.json` with the selected image-based
  questions and `yes` or `no` labels. The reproduction uses a 450-question
  subset, not the full benchmark. Supply the original question including its
  yes/no instruction. To compute grouped qAcc and fAcc as well as aAcc, keep
  `category`, `subcategory`, `visual_input`, `set_id`, `figure_id` and
  `question_id` in each row's `metadata`. Group metrics refer only to the
  supplied rows.
- **OCRBench**: use `ocrbench.json` with all 1,000 questions. Set `category`
  to the official question type and `scoring.answers` to the list of accepted
  strings. A single `label` can stand in for a one-element list. Supply the
  original question without adding an output template.

## Evaluation

Each command starts its own local RAVE endpoint, processes one question at a
time and shuts down the endpoint on exit. By default the output directory is
`outputs/<adapter>/<dataset>/`. Use a fresh `--output-dir` for each new run.
Use `--validate` or `--dry-run` instead of `--run` to check inputs or print the
server command without loading a checkpoint. Override an input with
`--manifest /path/to/manifest.json`.

```bash
python -m evaluation.pixelreasoner --dataset hallusionbench --run
python -m evaluation.deepeyesv2    --dataset hallusionbench --run
python -m evaluation.pyvision      --dataset hallusionbench --run

python -m evaluation.pixelreasoner --dataset ocrbench --run
python -m evaluation.deepeyesv2    --dataset ocrbench --run
python -m evaluation.pyvision      --dataset ocrbench --run
```

Defaults: `--gpu 0`, `--port 8019`, `--seed 44`, `--temperature 0.1`,
`--attention-layer 14` (one-indexed), `--controlled-tokens 32`, all query heads
and full greedy selection. Different simultaneous runs need different ports.
Use [rave/server.py](rave/server.py) for the paper controller.

### Answer protocols

The [OCRBench adapter](evaluation/ocrbench.py) appends this instruction once
for every model, before its native prompt template:

> Answer concisely with only the requested text. Preserve the original wording, language, units, percent signs, punctuation, and mathematical symbols exactly as shown.

DeepEyesV2 uses the released `<answer>...</answer>` protocol for OCRBench and
the explicit `Final answer:` protocol for HallusionBench. OCR transcriptions,
including addresses beginning with `NO.`, never pass through binary answer
normalization. Pixel-Reasoner and PyVision retain their respective tool loops
and final-answer formats. OCRBench uses case-insensitive matching against
accepted strings, ignoring spaces for handwritten mathematical expressions.
There is no unit inference or label-based answer repair.

[Answer recovery](evaluation/answers.py) is separate from RAVE. Only when an
explicit final is missing and no technical failure occurred do we send one
fresh request to the same checkpoint at temperature zero. It receives the
original image and question, without the previous trajectory, labels or
tools. HallusionBench selects between Yes and No. OCRBench requests a direct
transcription with a 256-token limit. A submitted answer is never replaced
because it was incorrect. Failures and unresolved cases stay in the denominator.

- `results.jsonl`, `scored_results.json` and `metrics.json` contain the original
  rollouts and first-pass evaluation.
- `direct_answer/` contains the separate combined metrics and per-question
  decisions. Use `--no-direct-fallback` for first-pass evaluation only.
- `run_config.json` and `rave_events.jsonl` record the configuration and
  attention events. Keep outputs local.

Report the recovery rate and use the same protocol for a matched control.
Do not attribute the effect of an extra answer request to attention reallocation.

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream agents, weights and
benchmarks retain their own terms.
