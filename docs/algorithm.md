# Paper RAVE implementation

This document describes the released RAVE controller implemented in
`rave/server.py`. The lower-level model loading, visual-token alignment, and
SDPA hook infrastructure live in `rave/attention_backend.py`.

## Fixed method definition

- The intervention is applied independently to every selected query head. The
  default selects all heads; attention is not averaged across heads.
- On the latest visual-tool output, descending attention values are normalized
  and the cutoff is the maximum discrete-curvature point. Attention strictly
  above the cutoff is capped and its excess mass is recycled.
- Latest-output tokens above the cutoff seed farthest-point selection over all
  historical visual tokens, including the initial image and prior tool outputs.
- `--greedy-budget G` performs `min(G, |H|)` sequential selections. `all`
  performs `|H|` selections. Tokens not selected when the cap is reached retain
  their current nearest-reference distance.
- Historical token weights use the paper formula
  `h_j = gamma * v_j + (1 - a_j)`, where gamma is the ratio of mean inverse
  attention to mean diversity. Scores are divided by the token count of their
  source visual observation before global normalization.
- Recycled mass is added only to historical visual tokens. Non-visual
  attention is unchanged and total attention mass is conserved independently
  in each head.

## Reference configuration

The paper configuration uses decoder layer 14, all heads, a 32-token
post-tool intervention window, and `--greedy-budget 100`. The server also
accepts a positive integer or `all` for controlled sensitivity experiments.

The endpoint records the requested and resolved budget, historical token count,
head-wise greedy selection count, allocation scale, and FP32 conservation error
in its JSONL event log.
