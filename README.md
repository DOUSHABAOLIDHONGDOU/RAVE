<h1 align="center">RAVE</h1>

<p align="center">
  <strong>Rebalancing Attention over Visual Evidence</strong><br>
  Training-free mitigation of visual recency bias in multi-step visual reasoning
</p>

<p align="center">
  <a href="docs/algorithm.md"><strong>Method</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp;&middot;&nbsp;
  <a href="#models"><strong>Models</strong></a> &nbsp;&middot;&nbsp;
  <a href="#evaluation"><strong>Evaluation</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/assets/fig-method-1.pdf"><strong>Figure PDF</strong></a>
</p>

<p align="center">
  <a href="docs/assets/fig-method-1.pdf">
    <img src="docs/assets/fig-method-1.png" width="100%" alt="RAVE caps excessive attention on the most recent crop and redistributes it to earlier visual evidence, recovering a detail missing from the last crop.">
  </a>
</p>

**The last crop can leave out the answer.** In the example above, the latest
crop shows only the tree, even though the original image clearly shows a
giraffe. RAVE helps the model use what it saw earlier without changing its
weights or requesting another crop.

| (a) Recycle attention | (b) Restore earlier evidence |
| :--- | :--- |
| Find the maximum-curvature point on the ranked attention curve. Reclaim only the attention above that cutoff. | Redistribute the reclaimed attention to earlier tokens, favoring diverse visual content that received little attention. |

The [controller](rave/server.py) operates at **layer 14** for the first
**32 decoding steps** after each visual tool return by default.
[Algorithm and implementation details](docs/algorithm.md)

## Quick start

Use Linux, Python 3.10 and a CUDA-capable GPU. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python rave/server.py --self-test
python -m unittest discover -s tests
```

The self-test and unit tests do not require checkpoints or benchmark data.
The RAVE endpoint uses PyTorch SDPA. PyVision imports vLLM even in API mode.
The experiment environment also had FlashAttention 2.7.4.post1 installed;
the RAVE endpoint does not require a separate FlashAttention build.

## Models

Place weights under `checkpoints/` using the folder names below, or supply
`--model /path/to/checkpoint` to any adapter.

| Model and adapter | Checkpoint | Default folder |
|---|---|---|
| [Pixel-Reasoner-7B](evaluation/pixelreasoner.py) | [TIGER-Lab/PixelReasoner-RL-v1](https://huggingface.co/TIGER-Lab/PixelReasoner-RL-v1) | `PixelReasoner-RL-v1` |
| [DeepEyesV2-7B](evaluation/deepeyesv2.py) | [honglyhly/DeepEyesV2_7B_1031](https://huggingface.co/honglyhly/DeepEyesV2_7B_1031) | `DeepEyesV2_7B_1031` |
| [PyVision-Image-7B](evaluation/pyvision.py) | [Agents-X/PyVision-Image-7B-RL](https://huggingface.co/Agents-X/PyVision-Image-7B-RL) | `PyVision-Image-7B-RL` |

Pixel-Reasoner uses the included crop loop. DeepEyesV2 and PyVision also need
the upstream agents. Run tool-enabled evaluation in an isolated environment
without credentials or private files; the agents execute generated code.

<details>
<summary><strong>DeepEyesV2 and PyVision: install the upstream agents</strong></summary>

PyVision needs the **evaluation repository**. Use the following pinned revisions:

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
with image bytes. PyVision uses its own Python executor.

</details>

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

### HallusionBench

```bash
python -m evaluation.pixelreasoner --dataset hallusionbench --run
python -m evaluation.deepeyesv2    --dataset hallusionbench --run
python -m evaluation.pyvision      --dataset hallusionbench --run
```

### OCRBench

```bash
python -m evaluation.pixelreasoner --dataset ocrbench --run
python -m evaluation.deepeyesv2    --dataset ocrbench --run
python -m evaluation.pyvision      --dataset ocrbench --run
```

<details>
<summary><strong>Runtime defaults for both benchmarks</strong></summary>

| Setting | Default |
| :--- | :--- |
| GPU and endpoint | `--gpu 0 --port 8019` |
| Sampling | `--seed 44 --temperature 0.1` |
| Intervention | `--attention-layer 14 --controlled-tokens 32` (one-indexed layer) |
| Token selection | All query heads, full greedy selection |

Use different ports for simultaneous runs.

</details>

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

### Outputs

| Files | Contents |
| :--- | :--- |
| `results.jsonl`, `scored_results.json`, `metrics.json` | Original rollouts and first-pass evaluation |
| `direct_answer/` | Combined metrics and per-question decisions after recovery |
| `run_config.json`, `rave_events.jsonl` | Configuration and attention events |

Use `--no-direct-fallback` for first-pass evaluation only.
Report the recovery rate and use the same protocol for a matched control.
Do not attribute the effect of an extra answer request to attention reallocation.

## License

RAVE is released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE)
for upstream projects. We do not redistribute checkpoints, benchmark data,
generated predictions or experimental results.
