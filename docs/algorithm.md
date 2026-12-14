# Rebalancing Attention over Visual Evidence

[Project overview](../README.md) &middot; [Controller](../rave/server.py) &middot; [Figure PDF](assets/fig-method-1.pdf)

[![RAVE recycles excess attention from the latest tool output and redistributes it across earlier visual evidence.](assets/fig-method-1.png)](assets/fig-method-1.pdf)

The reference entry point is `rave/server.py`. It installs the RAVE controller
in the Qwen2.5-VL hooks in `rave/attention_backend.py`. Run the server, not
the standalone legacy controller in the backend.

## Schedule and representation

- Default: decoder layer 14 (one-indexed), all query heads, first 32 predictions
  after each visual tool return. A prefill's last query predicts token one.
  Text-only returns do not start a window. No initial image or no visual return
  means no intervention.
- The visual features are the inputs to the first decoder block, before
  positional transformations. The attention row is post-softmax, with no
  renormalization over just the visual tokens.

## Shared plan

1. Let `a` be the mean of the selected heads. Sort the latest observation's
   attention in descending order. The paper does not prescribe a smoothing
   family. We normalize ranks and values to [0, 1], smooth the interior control
   values with [1, 2, 1]/4 (fixed endpoints), and fit a uniform cubic B-spline.
   At each interior rank use its analytic curvature
   `abs(f'') / (1 + f'^2)^(3/2)`. Use the original attention value at the
   first maximum as tau. The donor set S contains only values strictly above
   tau. The mean budget is the sum of their excesses over tau.
2. Starting from S, use cosine distance and greedily add the farthest historical
   token, recording its distance to the nearest reference **before** adding it.
   History includes the initial image and prior tool returns. The default
   `--greedy-budget all` visits every token. An explicit integer is an ablation:
   unvisited tokens take their remaining nearest distance at the cutoff.
3. With diversity d and inverse attention s = 1 - a on the historical tokens,
   set gamma = mean(d) / mean(s) and score = gamma * s + d. Divide each score
   by the visual token count of its source observation, then normalize over
   all history to get shared weights w. Leave degenerate rows unchanged
   (e.g. no excess, fewer than three latest tokens, or zero total score).

## Writing the mean back to heads

The paper specifies the mean update but not its lift to individual heads.
For donor i, multiply every selected head's attention by tau / a_i. This
sets the mean to tau without subtracting a fixed amount from near-zero heads.
Each head redistributes its own removed mass using w. Thus the mean historical
gain equals the mean budget times w, each head conserves its visual mass in
FP32 up to rounding, and text, non-donors and unselected heads are unchanged.

The event log reports head mode, curvature method, selection count, historical
token count, mean budget, adaptive scale, and the maximum per-head conservation
error before casting back to the model dtype. Version 1 used independent
head plans, unsmoothed discrete curvature and a default cap of 100.
