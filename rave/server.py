#!/usr/bin/env python3
"""Paper-aligned RAVE endpoint with a configurable greedy FPS budget.

The existing maximum-chord RECALL endpoint remains unchanged.  This module
reuses only its model loading, visual-token alignment, generation, and SDPA
hook infrastructure.  Localization, historical-token scoring, and attention
reallocation implement the RAVE definition used by the paper.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch

try:
    from . import attention_backend as recall
except ImportError:
    import attention_backend as recall


METHOD_NAME = "rave_greedy_fps_attention"
METHOD_VERSION = 1
DEFAULT_GREEDY_BUDGET = 100
ACTIVE_GREEDY_BUDGET: int | None = DEFAULT_GREEDY_BUDGET


def _historical_names(
    visual_features: dict[str, torch.Tensor], latest: str
) -> list[str]:
    names = [
        name
        for name in visual_features
        if name == "I0" or (name.startswith("V") and int(name[1:]) < int(latest[1:]))
    ]
    names.sort(key=lambda name: (0, 0) if name == "I0" else (1, int(name[1:])))
    return names


def _curvature_head_plan(
    current_attention: torch.Tensor,
) -> tuple[str, dict[str, Any] | None]:
    """Locate the ranked-curve knee independently for one attention head."""
    token_count = int(current_attention.numel())
    if token_count < 3:
        return "current_crop_lt_3_tokens", None
    sorted_attention, sorted_indices = torch.sort(
        current_attention.float(), descending=True, stable=True
    )
    span = sorted_attention[0] - sorted_attention[-1]
    if not bool(span > torch.finfo(torch.float32).eps):
        return "current_crop_attention_constant", None

    y = (sorted_attention - sorted_attention[-1]) / span
    delta_x = 1.0 / float(token_count - 1)
    first = (y[2:] - y[:-2]) / (2.0 * delta_x)
    second = (y[2:] - 2.0 * y[1:-1] + y[:-2]) / (delta_x**2)
    curvature = second.abs() / torch.pow(1.0 + first.square(), 1.5)
    if not bool(torch.isfinite(curvature).all()):
        return "nonfinite_curvature", None
    internal_index = int(torch.argmax(curvature).item())
    knee_index = internal_index + 1
    tau = sorted_attention[knee_index]
    selected_mask = current_attention.float() > tau
    selected_indices = torch.nonzero(selected_mask, as_tuple=False).flatten()
    if not int(selected_indices.numel()):
        return "empty_dominant_set", None
    recovered = torch.clamp(
        current_attention.float()[selected_indices] - tau, min=0.0
    )
    budget = recovered.sum()
    if not bool(budget > 0):
        return "zero_recovery_budget", None
    return "planned", {
        "tau": tau,
        "budget": budget,
        "selected_indices": selected_indices,
        "selected_key": tuple(int(value) for value in selected_indices.tolist()),
        "knee_rank_one_indexed": knee_index + 1,
        "maximum_curvature": curvature[internal_index],
    }


@dataclass
class GreedyResult:
    distances: torch.Tensor
    selections: int
    historical_tokens: int
    used_pairwise_cache: bool


class GreedyGeometry:
    """Cache visual geometry across the W post-tool prediction steps."""

    def __init__(
        self,
        visual_features: dict[str, torch.Tensor],
        historical_names: list[str],
        latest: str,
        greedy_budget: int | None,
    ) -> None:
        self.historical_names = tuple(historical_names)
        self.latest = latest
        self.greedy_budget = greedy_budget
        self.counts = tuple(int(visual_features[name].shape[0]) for name in historical_names)
        historical = torch.cat(
            [visual_features[name].float() for name in historical_names], dim=0
        )
        self.historical = torch.nn.functional.normalize(historical, dim=-1)
        self.latest_features = torch.nn.functional.normalize(
            visual_features[latest].float(), dim=-1
        )
        self.results: dict[tuple[int, ...], GreedyResult] = {}
        self.pairwise_distances: torch.Tensor | None = None

    @property
    def historical_token_count(self) -> int:
        return int(self.historical.shape[0])

    @property
    def selection_count(self) -> int:
        if self.greedy_budget is None:
            return self.historical_token_count
        return min(self.greedy_budget, self.historical_token_count)

    def _initial_nearest(self, selected_key: tuple[int, ...]) -> torch.Tensor:
        anchors = self.latest_features[list(selected_key)]
        anchor_count = max(1, int(anchors.shape[0]))
        chunk_size = max(
            1, min(1024, recall.SIMILARITY_CHUNK_ELEMENTS // anchor_count)
        )
        chunks: list[torch.Tensor] = []
        for start in range(0, self.historical_token_count, chunk_size):
            similarity = (
                self.historical[start : start + chunk_size]
                @ anchors.transpose(0, 1)
            )
            chunks.append(1.0 - similarity.max(dim=-1).values)
        return torch.clamp(torch.cat(chunks), min=0.0)

    def _pairwise(self) -> torch.Tensor:
        if self.pairwise_distances is None:
            similarity = self.historical @ self.historical.transpose(0, 1)
            self.pairwise_distances = torch.clamp(1.0 - similarity, min=0.0)
        return self.pairwise_distances

    def resolve_many(self, selected_keys: list[tuple[int, ...]]) -> None:
        missing = list(dict.fromkeys(key for key in selected_keys if key not in self.results))
        if not missing:
            return
        historical_count = self.historical_token_count
        steps = self.selection_count
        nearest = torch.stack([self._initial_nearest(key) for key in missing])
        selected = torch.zeros_like(nearest, dtype=torch.bool)
        diversity = torch.zeros_like(nearest)

        # For large budgets, one historical-historical GEMM is much cheaper
        # than repeating a hidden-size dot product for every head and step.
        use_pairwise = steps * len(missing) >= historical_count
        pairwise = self._pairwise() if use_pairwise else None
        rows = torch.arange(len(missing), device=nearest.device)
        for _ in range(steps):
            candidates = nearest.masked_fill(selected, -1.0)
            indices = torch.argmax(candidates, dim=1)
            values = candidates[rows, indices]
            diversity[rows, indices] = values
            selected[rows, indices] = True
            if pairwise is not None:
                distance_to_new = pairwise[:, indices].transpose(0, 1)
            else:
                references = self.historical[indices]
                distance_to_new = torch.clamp(
                    1.0 - self.historical @ references.transpose(0, 1), min=0.0
                ).transpose(0, 1)
            nearest = torch.minimum(nearest, distance_to_new)
        diversity[~selected] = nearest[~selected]

        for index, key in enumerate(missing):
            self.results[key] = GreedyResult(
                distances=diversity[index],
                selections=steps,
                historical_tokens=historical_count,
                used_pairwise_cache=use_pairwise,
            )

    def split(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        offset = 0
        for name, count in zip(self.historical_names, self.counts):
            result[name] = flat[offset : offset + count]
            offset += count
        return result


def redistribute_attention(
    attention: torch.Tensor,
    visual_features: dict[str, torch.Tensor],
    source_positions: dict[str, list[int]],
    latest: str,
    greedy_budget: int | None,
    selected_heads: tuple[int, ...] | None = None,
    geometry: GreedyGeometry | None = None,
) -> tuple[torch.Tensor, dict[str, Any], GreedyGeometry | None]:
    """Apply paper RAVE independently to selected heads of ``[heads, keys]``."""
    if attention.ndim != 2:
        raise ValueError(f"attention must have shape [heads, keys], got {tuple(attention.shape)}")
    head_count = int(attention.shape[0])
    heads = tuple(range(head_count)) if selected_heads is None else selected_heads
    if not heads:
        raise ValueError("selected_heads must contain at least one head")
    if len(set(heads)) != len(heads) or min(heads) < 0 or max(heads) >= head_count:
        raise ValueError(
            f"selected_heads must be unique zero-indexed values in [0, {head_count - 1}]"
        )
    historical_names = _historical_names(visual_features, latest)
    if not historical_names:
        return attention, {
            "applied": False,
            "reason": "no_historical_visual_image",
            "heads_total": head_count,
            "heads_selected": len(heads),
            "heads_adjusted": 0,
        }, geometry
    if latest not in source_positions:
        raise RuntimeError(f"latest visual source {latest!r} has no token positions")
    if geometry is None:
        geometry = GreedyGeometry(
            visual_features, historical_names, latest, greedy_budget
        )
    elif (
        geometry.historical_names != tuple(historical_names)
        or geometry.latest != latest
        or geometry.greedy_budget != greedy_budget
    ):
        raise ValueError("Greedy geometry does not match the current visual layout")

    current_positions = source_positions[latest]
    current_attention = attention[:, current_positions]
    plans = {head: _curvature_head_plan(current_attention[head]) for head in heads}
    geometry.resolve_many(
        [
            plan["selected_key"]
            for status, plan in plans.values()
            if status == "planned" and plan is not None
        ]
    )

    adjusted = attention.float().clone()
    head_records: list[dict[str, Any]] = []
    for head in heads:
        status, plan = plans[head]
        if status != "planned" or plan is None:
            head_records.append({"head": head, "status": status})
            continue
        greedy = geometry.results[plan["selected_key"]]
        diversity = greedy.distances
        historical_positions = [
            position for name in historical_names for position in source_positions[name]
        ]
        original_historical_attention = attention[head, historical_positions].float()
        sufficiency = 1.0 - original_historical_attention
        diversity_mean = diversity.mean()
        if not bool(diversity_mean > torch.finfo(torch.float32).eps):
            head_records.append({"head": head, "status": "zero_diversity_mean"})
            continue
        gamma = sufficiency.mean() / diversity_mean
        scores = gamma * diversity + sufficiency
        offset = 0
        normalized_parts: list[torch.Tensor] = []
        for count in geometry.counts:
            normalized_parts.append(scores[offset : offset + count] / float(count))
            offset += count
        normalized_scores = torch.cat(normalized_parts)
        score_sum = normalized_scores.sum()
        if not bool(score_sum > 0) or not bool(torch.isfinite(normalized_scores).all()):
            head_records.append({"head": head, "status": "invalid_allocation_scores"})
            continue

        before_sum = adjusted[head].sum()
        selected_indices = plan["selected_indices"]
        selected_global = [
            current_positions[int(index)] for index in selected_indices.tolist()
        ]
        adjusted[head, selected_global] = plan["tau"]
        weights = normalized_scores / score_sum
        adjusted[head, historical_positions] += plan["budget"] * weights
        conservation_error = float((adjusted[head].sum() - before_sum).abs().item())
        if bool((adjusted[head] < -1e-7).any()):
            adjusted[head] = attention[head].float()
            head_records.append({"head": head, "status": "negative_attention_rollback"})
            continue
        head_records.append(
            {
                "head": head,
                "status": "adjusted",
                "selected_latest_tokens": int(selected_indices.numel()),
                "knee_rank_one_indexed": int(plan["knee_rank_one_indexed"]),
                "maximum_curvature": float(plan["maximum_curvature"].item()),
                "tau": float(plan["tau"].item()),
                "recycled_budget": float(plan["budget"].item()),
                "adaptive_gamma": float(gamma.item()),
                "greedy_selections": greedy.selections,
                "historical_tokens": greedy.historical_tokens,
                "remaining_tokens_after_cap": greedy.historical_tokens - greedy.selections,
                "used_pairwise_cache": greedy.used_pairwise_cache,
                "conservation_error_fp32": conservation_error,
            }
        )

    status_counts = Counter(record["status"] for record in head_records)
    heads_adjusted = int(status_counts.get("adjusted", 0))
    telemetry = {
        "applied": heads_adjusted > 0,
        "reason": "adjusted" if heads_adjusted else "all_heads_degenerate",
        "localization": "discrete_maximum_curvature",
        "head_mode": "independent",
        "greedy_budget_requested": "all" if greedy_budget is None else greedy_budget,
        "greedy_budget_resolved": geometry.selection_count,
        "latest_crop": latest,
        "historical_images": historical_names,
        "historical_tokens": geometry.historical_token_count,
        "heads_total": head_count,
        "heads_selected": len(heads),
        "selected_heads_zero_indexed": list(heads),
        "heads_adjusted": heads_adjusted,
        "head_status_counts": dict(status_counts),
        "head_records": head_records,
    }
    if not heads_adjusted:
        return attention, telemetry, geometry
    return adjusted.to(attention.dtype), telemetry, geometry


class RaveController(recall.MaximumChordDistanceController):
    def __init__(
        self,
        layer_number: int = recall.DEFAULT_LAYER,
        controlled_tokens: int = recall.DEFAULT_CONTROLLED_TOKENS,
        selected_heads: tuple[int, ...] | None = None,
        observe_only: bool = False,
    ) -> None:
        self.greedy_budget = ACTIVE_GREEDY_BUDGET
        self.greedy_geometry: GreedyGeometry | None = None
        super().__init__(
            layer_number=layer_number,
            controlled_tokens=controlled_tokens,
            selected_heads=selected_heads,
            observe_only=observe_only,
        )

    def disarm(self) -> None:
        super().disarm()
        self.greedy_geometry = None

    def maybe_adjust(
        self,
        *,
        layer_index: int | None,
        raw_scores: torch.Tensor,
        attention_mask: torch.Tensor | None,
        is_generation_start: bool | None = None,
    ) -> torch.Tensor | None:
        del layer_index
        if not self.enabled or self.steps_seen >= self.controlled_tokens:
            return None
        key_count = int(raw_scores.shape[-1])
        if key_count < self.expected_prefix_length or raw_scores.shape[0] != 1:
            return None
        if not is_generation_start and raw_scores.shape[-2] != 1:
            return None
        self.steps_seen += 1
        scores = raw_scores.float()
        if attention_mask is not None:
            scores = scores + attention_mask[:, :, :, :key_count].float()
        natural = torch.softmax(scores, dim=-1, dtype=torch.float32)
        if not bool(torch.isfinite(natural).all()):
            self.step_records.append(
                {
                    "prediction_step": self.steps_seen,
                    "applied": False,
                    "reason": "nonfinite_attention_scores",
                }
            )
            return None
        if not self.visual_features:
            self.step_records.append(
                {
                    "prediction_step": self.steps_seen,
                    "applied": False,
                    "reason": "visual_features_not_captured",
                }
            )
            return None
        adjusted, record, self.greedy_geometry = redistribute_attention(
            natural[0, :, -1, :],
            self.visual_features,
            self.source_positions,
            str(self.latest),
            self.greedy_budget,
            selected_heads=self.selected_heads,
            geometry=self.greedy_geometry,
        )
        record = {"prediction_step": self.steps_seen, **record}
        if self.observe_only:
            record["applied"] = False
            record["reason"] = "observe_only"
            self.step_records.append(record)
            return None
        self.step_records.append(record)
        if not record["applied"]:
            return None
        self.steps_adjusted += 1
        result = natural.clone()
        result[0, :, -1, :] = adjusted
        return result.to(raw_scores.dtype)

    def telemetry(self) -> dict[str, Any]:
        result = super().telemetry()
        result.update(
            {
                "method": METHOD_NAME,
                "version": METHOD_VERSION,
                "localization": "discrete_maximum_curvature",
                "head_mode": "independent",
                "greedy_budget": (
                    "all" if self.greedy_budget is None else self.greedy_budget
                ),
            }
        )
        return result


def run_self_tests() -> None:
    torch.manual_seed(2027)
    features = {
        "I0": torch.randn(7, 12),
        "V1": torch.randn(5, 12),
        "V2": torch.randn(8, 12),
    }
    positions = {
        "I0": list(range(0, 7)),
        "V1": list(range(7, 12)),
        "V2": list(range(12, 20)),
    }
    row = torch.tensor(
        [
            [0.01] * 12
            + [0.34, 0.18, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01]
            + [0.04, 0.03, 0.02],
            [0.012] * 12
            + [0.30, 0.16, 0.11, 0.08, 0.05, 0.03, 0.02, 0.01]
            + [0.04, 0.03, 0.02],
        ],
        dtype=torch.float32,
    )
    row = row / row.sum(dim=-1, keepdim=True)
    adjusted_one, telemetry_one, geometry_one = redistribute_attention(
        row, features, positions, "V2", 1
    )
    adjusted_all, telemetry_all, geometry_all = redistribute_attention(
        row, features, positions, "V2", None
    )
    for adjusted, telemetry in (
        (adjusted_one, telemetry_one),
        (adjusted_all, telemetry_all),
    ):
        assert telemetry["applied"]
        assert telemetry["head_mode"] == "independent"
        assert telemetry["heads_adjusted"] == row.shape[0]
        assert torch.allclose(adjusted.sum(dim=-1), row.sum(dim=-1), atol=1e-6)
        assert bool(torch.isfinite(adjusted).all())
        assert bool((adjusted >= -1e-7).all())
    assert telemetry_one["greedy_budget_resolved"] == 1
    assert telemetry_all["greedy_budget_resolved"] == 12
    assert geometry_one is not None and geometry_all is not None
    assert any(
        not torch.equal(geometry_one.results[key].distances, geometry_all.results[key].distances)
        for key in geometry_one.results
    )
    print("paper_rave_server self-tests: PASS")


def parse_wrapper_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--greedy-budget", default=str(DEFAULT_GREEDY_BUDGET))
    args, remaining = parser.parse_known_args()
    value = str(args.greedy_budget).strip().lower()
    if value == "all":
        args.greedy_budget = None
    else:
        try:
            parsed = int(value)
        except ValueError:
            parser.error("--greedy-budget must be a positive integer or 'all'")
        if parsed < 1:
            parser.error("--greedy-budget must be positive")
        args.greedy_budget = parsed
    return args, remaining


def main() -> None:
    global ACTIVE_GREEDY_BUDGET
    args, remaining = parse_wrapper_args()
    ACTIVE_GREEDY_BUDGET = args.greedy_budget
    if "--self-test" in remaining:
        run_self_tests()
        return
    recall.METHOD_NAME = METHOD_NAME
    recall.METHOD_VERSION = METHOD_VERSION
    recall.MaximumChordDistanceController = RaveController
    sys.argv = [sys.argv[0], *remaining]
    recall.main()


if __name__ == "__main__":
    main()
