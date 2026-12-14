#!/usr/bin/env python3
"""Head-averaged RAVE with a smooth ranked-attention cutoff and greedy FPS."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

try:
    from . import attention_backend as recall
except ImportError:
    import attention_backend as recall


METHOD_NAME = "rave_greedy_fps_attention"
METHOD_VERSION = 2
DEFAULT_GREEDY_BUDGET = None
ACTIVE_GREEDY_BUDGET: int | None = DEFAULT_GREEDY_BUDGET
LOCALIZATION = "smoothed_cubic_bspline_curvature"
HEAD_MODE = "mean"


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


def _rank_curvature(y: torch.Tensor) -> torch.Tensor:
    """Curvature of a uniform cubic B-spline at interior normalized ranks."""
    # Smooth the control ordinates with a binomial filter, fixing both ends.
    control = y.clone()
    control[1:-1] = (y[:-2] + 2 * y[1:-1] + y[2:]) / 4
    # Analytic first and second derivatives of the cubic basis at its knots.
    dx = 1.0 / (y.numel() - 1)
    first = (control[2:] - control[:-2]) / (2 * dx)
    second = (control[2:] - 2 * control[1:-1] + control[:-2]) / (dx * dx)
    return second.abs() / (1 + first.square()).pow(1.5)


def _curvature_plan(
    current_attention: torch.Tensor,
) -> tuple[str, dict[str, Any] | None]:
    """Locate the knee of the latest observation's head-mean attention."""
    token_count = int(current_attention.numel())
    if token_count < 3:
        return "current_crop_lt_3_tokens", None
    sorted_attention, _ = torch.sort(
        current_attention.float(), descending=True, stable=True
    )
    span = sorted_attention[0] - sorted_attention[-1]
    if not bool(span > torch.finfo(torch.float32).eps):
        return "current_crop_attention_constant", None

    y = (sorted_attention - sorted_attention[-1]) / span
    curvature = _rank_curvature(y)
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
            # Cache the geometry once per tool return. Compute in blocks to
            # avoid a quadratic allocation on the GPU alongside the KV cache.
            n = self.historical_token_count
            matrix = torch.empty((n, n), dtype=torch.float32, device="cpu")
            block = max(1, 16_000_000 // n)
            for start in range(0, n, block):
                sim = self.historical[start : start + block] @ self.historical.T
                matrix[start : start + block].copy_(sim.neg_().add_(1).clamp_min_(0))
            self.pairwise_distances = matrix
        return self.pairwise_distances

    def resolve(self, selected_key: tuple[int, ...]) -> GreedyResult:
        if selected_key in self.results:
            return self.results[selected_key]
        n = self.historical_token_count
        steps = self.selection_count
        nearest = self._initial_nearest(selected_key)
        # FPS is sequential. For a full traversal, scan contiguous host rows
        # rather than launching multiple CUDA kernels per selected token.
        use_pairwise = steps == n and n <= 32768
        if use_pairwise:
            pairwise = self._pairwise().numpy()
            remaining = nearest.cpu().numpy()
            distances = np.empty_like(remaining)
            for _ in range(n):
                index = remaining.argmax()
                distances[index] = remaining[index]
                remaining[index] = -1.0
                np.minimum(remaining, pairwise[index], out=remaining)
            diversity = torch.from_numpy(distances).to(nearest.device)
        else:
            # Linear workspace for long contexts or explicitly capped ablations.
            diversity = torch.zeros_like(nearest)
            for _ in range(steps):
                index = nearest.argmax().view(1)
                diversity.scatter_(0, index, nearest.gather(0, index))
                nearest.index_fill_(0, index, -1.0)
                reference = self.historical.index_select(0, index).squeeze(0)
                distance = (1.0 - self.historical @ reference).clamp_min_(0)
                nearest = torch.minimum(nearest, distance)
            diversity = torch.where(nearest < 0, diversity, nearest)
        result = GreedyResult(diversity, steps, n, use_pairwise)
        self.results[selected_key] = result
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
    """Compute one shared plan and realize its mean update without negative heads."""
    if attention.ndim != 2:
        raise ValueError(f"attention must have shape [heads, keys], got {tuple(attention.shape)}")
    head_count = int(attention.shape[0])
    heads = tuple(range(head_count)) if selected_heads is None else selected_heads
    if not heads or len(set(heads)) != len(heads) or min(heads) < 0 or max(heads) >= head_count:
        raise ValueError("selected_heads must be nonempty, unique and in range")
    if greedy_budget is not None and greedy_budget < 1:
        raise ValueError("greedy_budget must be positive or None")
    historical_names = _historical_names(visual_features, latest)
    telemetry = {
        "applied": False,
        "localization": LOCALIZATION,
        "head_mode": HEAD_MODE,
        "greedy_budget_requested": "all" if greedy_budget is None else greedy_budget,
        "latest_crop": latest,
        "historical_images": historical_names,
        "heads_total": head_count,
        "heads_selected": len(heads),
        "selected_heads_zero_indexed": list(heads),
        "heads_adjusted": 0,
    }
    if not historical_names:
        return attention, {**telemetry, "reason": "no_historical_visual_image"}, geometry
    if geometry is None:
        geometry = GreedyGeometry(visual_features, historical_names, latest, greedy_budget)
    elif (
        geometry.historical_names != tuple(historical_names)
        or geometry.latest != latest
        or geometry.greedy_budget != greedy_budget
    ):
        raise ValueError("Greedy geometry does not match the current visual layout")

    current_positions = source_positions[latest]
    historical_positions = [p for name in historical_names for p in source_positions[name]]
    head_idx = torch.tensor(heads, device=attention.device)
    rows = attention.index_select(0, head_idx).float()
    mean_row = rows.mean(dim=0)
    current = mean_row[current_positions]
    status, plan = _curvature_plan(current)
    if plan is None:
        return attention, {**telemetry, "reason": status}, geometry

    greedy = geometry.resolve(plan["selected_key"])
    diversity = greedy.distances
    sufficiency = 1.0 - mean_row[historical_positions]
    if not bool(sufficiency.mean() > 0):
        return attention, {**telemetry, "reason": "zero_sufficiency_mean"}, geometry
    gamma = diversity.mean() / sufficiency.mean()
    scores = gamma * sufficiency + diversity
    normalized = torch.cat([
        part / count for part, count in zip(scores.split(geometry.counts), geometry.counts)
    ])
    total = normalized.sum()
    if not bool(torch.isfinite(total) & (total > 0)):
        return attention, {**telemetry, "reason": "invalid_allocation_scores"}, geometry
    weights = normalized / total

    # Scale each donor column by tau / mean_i. Its new mean is exactly tau;
    # each head gives its own freed mass to the same distribution over H.
    donors = [current_positions[i] for i in plan["selected_key"]]
    donor_values = rows[:, donors]
    capped = donor_values * (plan["tau"] / mean_row[donors])
    budgets = (donor_values - capped).sum(dim=1, keepdim=True)
    before = rows[:, historical_positions]
    after = before + budgets * weights
    rows[:, donors] = capped
    rows[:, historical_positions] = after
    adjusted = attention.clone()
    adjusted.index_copy_(0, head_idx, rows.to(attention.dtype))
    error = (after.sum(1) - before.sum(1) - budgets.squeeze(1)).abs().max()
    telemetry.update({
        "applied": True,
        "reason": "adjusted",
        "heads_adjusted": int((budgets > 0).sum().item()),
        "selected_latest_tokens": len(donors),
        "knee_rank_one_indexed": plan["knee_rank_one_indexed"],
        "maximum_curvature": float(plan["maximum_curvature"].item()),
        "tau": float(plan["tau"].item()),
        "recycled_budget": float(plan["budget"].item()),
        "adaptive_gamma": float(gamma.item()),
        "greedy_budget_resolved": greedy.selections,
        "historical_tokens": greedy.historical_tokens,
        "remaining_tokens_after_cap": greedy.historical_tokens - greedy.selections,
        "used_pairwise_cache": greedy.used_pairwise_cache,
        "conservation_error_fp32": float(error.item()),
    })
    return adjusted, telemetry, geometry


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
                "localization": LOCALIZATION,
                "head_mode": HEAD_MODE,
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
        assert telemetry["head_mode"] == "mean"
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
    parser.add_argument("--greedy-budget", default="all")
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
