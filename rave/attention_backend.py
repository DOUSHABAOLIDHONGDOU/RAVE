#!/usr/bin/env python3
"""Shared Qwen2.5-VL runtime and attention-hook infrastructure for RAVE.

The released agents continue to own prompts, tool execution, observations, and
trajectory control. RAVE replaces the controller below while reusing model
loading, visual-token alignment, generation, and OpenAI-compatible serving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import threading
import time
import traceback
import types
import uuid
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn


METHOD_NAME = "maximum_chord_distance_visual_attention"
METHOD_VERSION = 1
DEFAULT_LAYER = 14
DEFAULT_CONTROLLED_TOKENS = 32
SIMILARITY_CHUNK_ELEMENTS = 2_000_000


@dataclass(frozen=True)
class VisualLayout:
    groups: dict[str, list[int]]
    latest: str | None
    triggered: bool
    image_count: int


def _image_items(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    return [
        item
        for item in content
        if isinstance(item, dict) and item.get("type") in {"image", "image_url"}
    ]


def to_qwen_messages(messages: Any, max_pixels: int) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("chat completion request requires a non-empty messages list")
    converted_messages: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise ValueError(f"messages[{message_index}] is not a role-bearing object")
        content = message.get("content", "")
        if content is None:
            content = ""
        if isinstance(content, str):
            converted_messages.append({"role": message["role"], "content": content})
            continue
        if not isinstance(content, list):
            raise ValueError(f"messages[{message_index}].content must be string or list")
        converted: list[dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                converted.append({"type": "text", "text": item["text"]})
            elif item.get("type") == "image_url":
                image_url = item.get("image_url")
                if isinstance(image_url, str):
                    image_url = {"url": image_url}
                if not isinstance(image_url, dict) or not isinstance(image_url.get("url"), str):
                    raise ValueError(f"messages[{message_index}] has malformed image_url")
                converted.append(
                    {"type": "image", "image": image_url["url"], "max_pixels": max_pixels}
                )
            elif item.get("type") == "image" and isinstance(item.get("image"), str):
                converted.append(
                    {"type": "image", "image": item["image"], "max_pixels": max_pixels}
                )
        converted_messages.append({"role": message["role"], "content": converted})
    return converted_messages


def visual_image_descriptors(messages: list[dict[str, Any]]) -> tuple[list[tuple[str, int]], bool]:
    """Return one source label per image in processor order and trigger state."""
    descriptors: list[tuple[str, int]] = []
    seen_assistant = False
    visual_return_depth = 0
    latest_visual_message: int | None = None
    for message_index, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant":
            seen_assistant = True
        images = _image_items(message.get("content"))
        if not images:
            continue
        if seen_assistant and role != "assistant":
            visual_return_depth += 1
            source = f"V{visual_return_depth}"
            latest_visual_message = message_index
        else:
            source = "I0"
        descriptors.extend((source, message_index) for _ in images)

    last_context_message = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if messages[index].get("role") != "system"
        ),
        None,
    )
    triggered = (
        visual_return_depth > 0
        and latest_visual_message is not None
        and latest_visual_message == last_context_message
    )
    return descriptors, triggered


def contiguous_token_runs(input_ids: torch.Tensor, token_id: int) -> list[list[int]]:
    positions = torch.nonzero(input_ids == token_id, as_tuple=False).flatten().tolist()
    if not positions:
        return []
    runs: list[list[int]] = [[int(positions[0])]]
    for position in positions[1:]:
        position = int(position)
        if position == runs[-1][-1] + 1:
            runs[-1].append(position)
        else:
            runs.append([position])
    return runs


def align_visual_layout(
    input_ids: torch.Tensor,
    image_token_id: int,
    messages: list[dict[str, Any]],
) -> VisualLayout:
    descriptors, triggered = visual_image_descriptors(messages)
    runs = contiguous_token_runs(input_ids, image_token_id)
    if len(runs) != len(descriptors):
        raise RuntimeError(
            "Cannot align processed visual tokens to message images: "
            f"token_runs={len(runs)}, message_images={len(descriptors)}"
        )
    groups: dict[str, list[int]] = {}
    for run, (source, _message_index) in zip(runs, descriptors):
        groups.setdefault(source, []).extend(run)
    visual_returns = sorted(
        (name for name in groups if name.startswith("V")), key=lambda name: int(name[1:])
    )
    latest = visual_returns[-1] if visual_returns else None
    return VisualLayout(
        groups=groups,
        latest=latest,
        triggered=bool(triggered and latest is not None),
        image_count=len(descriptors),
    )


def qwen_decoder_layers(model: Any) -> Any:
    candidates = (
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(model, "language_model", None), "layers", None),
    )
    for layers in candidates:
        if layers is not None and len(layers):
            return layers
    raise RuntimeError("Could not locate Qwen decoder layers")


def _minmax(values: torch.Tensor) -> torch.Tensor:
    minimum = values.min()
    span = values.max() - minimum
    if not bool(span > 0):
        return torch.zeros_like(values)
    return (values - minimum) / span


def _variance_against_selected(
    historical_features: torch.Tensor,
    selected_features: torch.Tensor,
) -> torch.Tensor:
    """Population variance of signed cosine similarities, computed in chunks."""
    selected = torch.nn.functional.normalize(selected_features.float(), dim=-1)
    count = max(1, int(selected.shape[0]))
    chunk_size = max(1, min(512, SIMILARITY_CHUNK_ELEMENTS // count))
    variances: list[torch.Tensor] = []
    for start in range(0, int(historical_features.shape[0]), chunk_size):
        historical = torch.nn.functional.normalize(
            historical_features[start : start + chunk_size].float(), dim=-1
        )
        similarities = historical @ selected.transpose(0, 1)
        variances.append(similarities.var(dim=-1, correction=0))
    return torch.cat(variances) if variances else historical_features.new_empty(0).float()


def _head_plan(current_attention: torch.Tensor) -> tuple[str, dict[str, Any] | None]:
    token_count = int(current_attention.numel())
    if token_count < 3:
        return "current_crop_lt_3_tokens", None
    sorted_attention, sorted_indices = torch.sort(
        current_attention.float(), descending=True, stable=True
    )
    value_span = sorted_attention[0] - sorted_attention[-1]
    if not bool(value_span > 0):
        return "current_crop_attention_constant", None
    ranks = torch.arange(token_count, device=current_attention.device, dtype=torch.float32)
    x = ranks / float(token_count - 1)
    y = (sorted_attention - sorted_attention[-1]) / value_span
    distances = (1.0 - x - y) / math.sqrt(2.0)
    internal = distances[1:-1]
    max_distance, internal_index = torch.max(internal, dim=0)
    if not bool(max_distance > 0):
        return "no_positive_chord_distance", None
    elbow_index = int(internal_index.item()) + 1
    tau = sorted_attention[elbow_index]
    selected_mask = current_attention.float() > tau
    selected_indices = torch.nonzero(selected_mask, as_tuple=False).flatten()
    selected_count = int(selected_indices.numel())
    if selected_count <= 1:
        return "selected_set_lt_2_tokens", None
    budget = torch.clamp(current_attention.float()[selected_indices] - tau, min=0.0).sum()
    if not bool(budget > 0):
        return "zero_recovery_budget", None
    return "planned", {
        "tau": tau,
        "budget": budget,
        "selected_indices": selected_indices,
        "selected_key": tuple(int(value) for value in selected_indices.tolist()),
        "elbow_rank_one_indexed": elbow_index + 1,
        "max_chord_distance": max_distance,
    }


def redistribute_attention(
    attention: torch.Tensor,
    visual_features: dict[str, torch.Tensor],
    source_positions: dict[str, list[int]],
    latest: str,
    selected_heads: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply the complete method to ``[heads, keys]`` post-softmax attention."""
    if attention.ndim != 2:
        raise ValueError(f"attention must have shape [heads, keys], got {tuple(attention.shape)}")
    head_count = int(attention.shape[0])
    selected = tuple(range(head_count)) if selected_heads is None else selected_heads
    if not selected:
        raise ValueError("selected_heads must contain at least one head")
    if len(set(selected)) != len(selected) or min(selected) < 0 or max(selected) >= head_count:
        raise ValueError(
            f"selected_heads must be unique zero-indexed values in [0, {head_count - 1}]"
        )
    historical_names = [
        name
        for name in visual_features
        if name == "I0" or (name.startswith("V") and int(name[1:]) < int(latest[1:]))
    ]
    historical_names.sort(key=lambda name: (0, 0) if name == "I0" else (1, int(name[1:])))
    if not historical_names:
        return attention, {
            "applied": False,
            "reason": "no_historical_visual_image",
            "heads_total": head_count,
            "heads_selected": len(selected),
            "selected_heads_zero_indexed": list(selected),
            "heads_adjusted": 0,
        }

    if latest not in source_positions:
        raise RuntimeError(f"latest visual source {latest!r} has no token positions")
    current_positions = source_positions[latest]
    current_attention = attention[:, current_positions]
    latest_visual_attention_shares = {
        str(head): float(current_attention[head].float().sum().item()) for head in selected
    }
    plans: dict[int, tuple[str, dict[str, Any] | None]] = {
        head: _head_plan(current_attention[head]) for head in selected
    }

    variance_cache: dict[tuple[int, ...], dict[str, torch.Tensor]] = {}
    for status, plan in plans.values():
        if status != "planned" or plan is None:
            continue
        selected_key = plan["selected_key"]
        if selected_key in variance_cache:
            continue
        selected_features = visual_features[latest][list(selected_key)]
        variance_cache[selected_key] = {
            name: _variance_against_selected(visual_features[name], selected_features)
            for name in historical_names
        }

    adjusted = attention.float().clone()
    head_records: list[dict[str, Any]] = []
    for head_index in selected:
        status, plan = plans[head_index]
        if status != "planned" or plan is None:
            head_records.append(
                {
                    "head": head_index,
                    "status": status,
                    "latest_visual_attention_share": latest_visual_attention_shares[
                        str(head_index)
                    ],
                }
            )
            continue
        variances = variance_cache[plan["selected_key"]]
        image_means = torch.stack([variances[name].mean() for name in historical_names])
        mean_sum = image_means.sum()
        if not bool(mean_sum > 0):
            head_records.append(
                {
                    "head": head_index,
                    "status": "zero_historical_variance",
                    "latest_visual_attention_share": latest_visual_attention_shares[
                        str(head_index)
                    ],
                }
            )
            continue

        before_sum = adjusted[head_index].sum()
        selected_indices = plan["selected_indices"]
        selected_global = [current_positions[int(index)] for index in selected_indices.tolist()]
        adjusted[head_index, selected_global] = plan["tau"]
        image_weights = image_means / mean_sum
        image_budgets: dict[str, float] = {}
        for image_index, name in enumerate(historical_names):
            if not bool(image_means[image_index] > 0):
                image_budgets[name] = 0.0
                continue
            positions = source_positions[name]
            original_image_attention = attention[head_index, positions].float()
            scores = _minmax(variances[name]) + (1.0 - _minmax(original_image_attention))
            score_sum = scores.sum()
            if not bool(score_sum > 0):
                # This should be unreachable for a non-empty image, but keep
                # the transaction atomic if a future processor yields no keys.
                adjusted[head_index] = attention[head_index].float()
                status = "zero_within_image_score"
                break
            image_budget = plan["budget"] * image_weights[image_index]
            adjusted[head_index, positions] += image_budget * (scores / score_sum)
            image_budgets[name] = float(image_budget.item())
        if status != "planned":
            head_records.append(
                {
                    "head": head_index,
                    "status": status,
                    "latest_visual_attention_share": latest_visual_attention_shares[
                        str(head_index)
                    ],
                }
            )
            continue

        conservation_error = float((adjusted[head_index].sum() - before_sum).abs().item())
        head_records.append(
            {
                "head": head_index,
                "status": "adjusted",
                "latest_visual_attention_share": latest_visual_attention_shares[
                    str(head_index)
                ],
                "selected_tokens": int(selected_indices.numel()),
                "elbow_rank_one_indexed": int(plan["elbow_rank_one_indexed"]),
                "tau": float(plan["tau"].item()),
                "budget": float(plan["budget"].item()),
                "max_chord_distance": float(plan["max_chord_distance"].item()),
                "image_budgets": image_budgets,
                "conservation_error_fp32": conservation_error,
            }
        )

    status_counts = Counter(record["status"] for record in head_records)
    heads_adjusted = int(status_counts.get("adjusted", 0))
    telemetry = {
        "applied": heads_adjusted > 0,
        "reason": "adjusted" if heads_adjusted else "all_heads_degenerate",
        "latest_crop": latest,
        "historical_images": historical_names,
        "heads_total": head_count,
        "heads_selected": len(selected),
        "selected_heads_zero_indexed": list(selected),
        "heads_adjusted": heads_adjusted,
        "latest_visual_attention_shares": latest_visual_attention_shares,
        "head_status_counts": dict(status_counts),
        "head_records": head_records,
    }
    if not heads_adjusted:
        return attention, telemetry
    return adjusted.to(attention.dtype), telemetry


class MaximumChordDistanceController:
    native_delta_mode = True

    def __init__(
        self,
        layer_number: int = DEFAULT_LAYER,
        controlled_tokens: int = DEFAULT_CONTROLLED_TOKENS,
        selected_heads: tuple[int, ...] | None = None,
        observe_only: bool = False,
    ) -> None:
        self.layer_number = int(layer_number)
        self.controlled_tokens = int(controlled_tokens)
        self.selected_heads = selected_heads
        self.observe_only = bool(observe_only)
        self.disarm()

    def arm(self, prefix_length: int, layout: VisualLayout, layer_count: int) -> None:
        self.disarm()
        if not 1 <= self.layer_number <= layer_count:
            raise ValueError(
                f"attention layer {self.layer_number} is outside model layers [1, {layer_count}]"
            )
        self.expected_prefix_length = int(prefix_length)
        self.source_positions = {name: list(positions) for name, positions in layout.groups.items()}
        self.latest = layout.latest
        self.enabled = bool(layout.triggered and self.latest and "I0" in self.source_positions)

    def disarm(self) -> None:
        self.enabled = False
        self.expected_prefix_length = 0
        self.source_positions: dict[str, list[int]] = {}
        self.latest: str | None = None
        self.visual_features: dict[str, torch.Tensor] = {}
        self.steps_seen = 0
        self.steps_adjusted = 0
        self.step_records: list[dict[str, Any]] = []

    def capture_input_features(self, hidden_states: torch.Tensor) -> None:
        if not self.enabled or self.visual_features:
            return
        if hidden_states.ndim != 3 or int(hidden_states.shape[0]) != 1:
            raise RuntimeError("Maximum-chord method currently requires batch size 1")
        if int(hidden_states.shape[1]) < self.expected_prefix_length:
            return
        self.visual_features = {
            name: hidden_states[0, positions].detach()
            for name, positions in self.source_positions.items()
        }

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

        # The prefill final row is prediction step one; each subsequent decode
        # row is one additional step. Degenerate steps still consume the window.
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
            record = {
                "prediction_step": self.steps_seen,
                "applied": False,
                "reason": "visual_features_not_captured",
            }
            self.step_records.append(record)
            return None

        adjusted, record = redistribute_attention(
            natural[0, :, -1, :],
            self.visual_features,
            self.source_positions,
            str(self.latest),
            selected_heads=self.selected_heads,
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
        return {
            "method": METHOD_NAME,
            "version": METHOD_VERSION,
            "attention_layer_one_indexed": self.layer_number,
            "controlled_tokens": self.controlled_tokens,
            "selected_heads_zero_indexed": (
                list(self.selected_heads) if self.selected_heads is not None else None
            ),
            "observe_only": self.observe_only,
            "enabled": self.enabled,
            "latest_crop": self.latest,
            "visual_token_counts": {
                name: len(positions) for name, positions in self.source_positions.items()
            },
            "steps_seen": self.steps_seen,
            "steps_adjusted": self.steps_adjusted,
            "steps": self.step_records,
        }


def install_qwen_controller(
    model: Any,
    controller: MaximumChordDistanceController,
    feature_source: MaximumChordDistanceController | None = None,
) -> Callable[[], None]:
    """Patch one Qwen attention layer and capture pre-LLM visual features."""
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen_module

    layers = qwen_decoder_layers(model)
    selected_attention = layers[controller.layer_number - 1].self_attn
    original_forward = selected_attention.forward

    def capture_first_layer_input(
        _module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        hidden_states = kwargs.get("hidden_states")
        if hidden_states is None and args:
            hidden_states = args[0]
        if isinstance(hidden_states, torch.Tensor):
            controller.capture_input_features(hidden_states)

    feature_hook = None
    if feature_source is None:
        feature_hook = layers[0].register_forward_pre_hook(
            capture_first_layer_input, with_kwargs=True
        )

    def controlled_forward(
        module: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None = None,
        past_key_value: Any | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        del output_attentions, use_cache

        def debug_tensor(name: str, value: torch.Tensor) -> None:
            if not os.environ.get("MAX_CHORD_DEBUG_FINITE"):
                return
            finite = torch.isfinite(value)
            finite_values = value[finite]
            minimum = float(finite_values.min().item()) if finite_values.numel() else math.nan
            maximum = float(finite_values.max().item()) if finite_values.numel() else math.nan
            print(
                f"[finite-debug] layer={controller.layer_number} {name}: "
                f"shape={tuple(value.shape)} dtype={value.dtype} "
                f"finite={int(finite.sum().item())}/{value.numel()} "
                f"min={minimum:.6g} max={maximum:.6g}",
                flush=True,
            )

        batch_size, query_count, _ = hidden_states.size()
        query_states = module.q_proj(hidden_states).view(
            batch_size, query_count, -1, module.head_dim
        ).transpose(1, 2)
        key_states = module.k_proj(hidden_states).view(
            batch_size, query_count, -1, module.head_dim
        ).transpose(1, 2)
        value_states = module.v_proj(hidden_states).view(
            batch_size, query_count, -1, module.head_dim
        ).transpose(1, 2)
        if position_embeddings is None:
            raise RuntimeError("Selected Qwen attention layer received no rotary embeddings")
        cos, sin = position_embeddings
        query_states, key_states = qwen_module.apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, module.rope_scaling["mrope_section"]
        )
        if past_key_value is not None:
            key_states, value_states = past_key_value.update(
                key_states,
                value_states,
                module.layer_idx,
                {"sin": sin, "cos": cos, "cache_position": cache_position},
            )

        attention_function = qwen_module.ALL_ATTENTION_FUNCTIONS["sdpa"]
        attention_output, _ = attention_function(
            module,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not module.training else module.attention_dropout,
            scaling=module.scaling,
            sliding_window=module.sliding_window,
            position_ids=position_ids,
            **kwargs,
        )

        key_count = int(key_states.shape[-2])
        is_prefill = query_count > 1 and key_count >= controller.expected_prefix_length
        is_decode = query_count == 1 and key_count >= controller.expected_prefix_length
        if controller.enabled and controller.steps_seen < controller.controlled_tokens and (is_prefill or is_decode):
            if feature_source is not None and not controller.visual_features:
                controller.visual_features = feature_source.visual_features
            expanded_keys = qwen_module.repeat_kv(key_states, module.num_key_value_groups)
            expanded_values = qwen_module.repeat_kv(value_states, module.num_key_value_groups)
            final_scores = (
                torch.matmul(query_states[:, :, -1:, :], expanded_keys.transpose(2, 3))
                * module.scaling
            )
            fp32_overflow_fallback = not bool(torch.isfinite(final_scores).all())
            if fp32_overflow_fallback:
                # Late decoder layers can exceed FP16's QK accumulation range
                # even when SDPA itself remains finite.
                final_scores = (
                    torch.matmul(
                        query_states[:, :, -1:, :].float(),
                        expanded_keys.transpose(2, 3).float(),
                    )
                    * module.scaling
                )
            final_mask = (
                attention_mask[:, :, -1:, :key_count] if attention_mask is not None else None
            )
            adjusted = controller.maybe_adjust(
                layer_index=getattr(module, "layer_idx", None),
                raw_scores=final_scores,
                attention_mask=final_mask,
                is_generation_start=is_prefill,
            )
            if fp32_overflow_fallback and controller.step_records:
                controller.step_records[-1]["fp32_qk_overflow_fallback"] = True
            if adjusted is not None:
                debug_tensor("attention_output_before", attention_output[:, -1:, :, :])
                debug_tensor("expanded_values", expanded_values)
                debug_tensor("adjusted_attention", adjusted)
                control_values = (
                    expanded_values.float() if fp32_overflow_fallback else expanded_values
                )
                calibrated = torch.matmul(adjusted, control_values).transpose(1, 2).contiguous()
                baseline_scores = final_scores
                if final_mask is not None:
                    baseline_scores = baseline_scores + final_mask.float()
                baseline = torch.softmax(
                    baseline_scores, dim=-1, dtype=torch.float32
                ).to(final_scores.dtype)
                baseline_output = torch.matmul(baseline, control_values).transpose(1, 2).contiguous()
                debug_tensor("calibrated_output", calibrated)
                debug_tensor("baseline_output", baseline_output)
                debug_tensor("attention_delta", calibrated - baseline_output)
                if fp32_overflow_fallback:
                    attention_output[:, -1:, :, :] = calibrated.to(attention_output.dtype)
                else:
                    attention_output[:, -1:, :, :] += calibrated - baseline_output
                debug_tensor("attention_output_after", attention_output[:, -1:, :, :])

        attention_output = attention_output.reshape(batch_size, query_count, -1).contiguous()
        projected = module.o_proj(attention_output)
        if controller.enabled:
            debug_tensor("projected_output", projected[:, -1:, :])
        return projected, None

    selected_attention.forward = types.MethodType(controlled_forward, selected_attention)

    def undo() -> None:
        selected_attention.forward = original_forward
        if feature_hook is not None:
            feature_hook.remove()

    return undo


def sample_fingerprint(messages: Any) -> str:
    encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def trajectory_fingerprint(messages: Any) -> str:
    """Keep all turns from one evaluator sample under one generation budget."""
    initial = next(
        (
            message
            for message in (messages or [])
            if isinstance(message, dict) and message.get("role") == "user"
        ),
        messages,
    )
    encoded = json.dumps(initial, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def repeated_output(text: str) -> bool:
    lines = [line.strip() for line in text[-16384:].splitlines() if len(line.strip()) >= 32]
    common_line = Counter(lines).most_common(1)
    if common_line and common_line[0][1] >= 6:
        return True
    tail = text[-4096:]
    for width in range(16, min(256, len(tail) // 8) + 1):
        block = tail[-width:]
        if sum(character.isalpha() for character in block) >= 8 and tail.endswith(block * 8):
            return True
    return False


class ProtocolStoppingCriteria:
    """Bound one HF generation turn at code/final boundaries and repetitions."""

    def __init__(
        self,
        tokenizer: Any,
        prompt_length: int,
        deadline: float,
        stop_strings: list[str],
        detect_final_answer: bool,
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.deadline = float(deadline)
        self.stop_strings = stop_strings
        self.detect_final_answer = bool(detect_final_answer)
        self.reason: str | None = None
        self.last_repeat_check = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        del scores, kwargs
        generated = input_ids[0, self.prompt_length :]
        if generated.numel() == 0:
            return False
        if time.monotonic() >= self.deadline:
            self.reason = "round_timeout"
            return True
        decoded: str | None = None
        if self.stop_strings or self.detect_final_answer:
            decoded = self.tokenizer.decode(generated[-4096:].tolist(), skip_special_tokens=False)
            if any(stop_string and stop_string in decoded for stop_string in self.stop_strings):
                self.reason = "request_stop_string"
                return True
            if self.detect_final_answer and re.search(
                r"(?im)^[ \t]*Final answer:[ \t]*[^\r\n]+?[ \t]*(?:</[\w-]+>[ \t]*)?\r?\n",
                decoded,
            ):
                self.reason = "final_answer"
                return True
        if generated.numel() - self.last_repeat_check >= 64:
            self.last_repeat_check = int(generated.numel())
            if decoded is None:
                decoded = self.tokenizer.decode(
                    generated[-4096:].tolist(), skip_special_tokens=False
                )
            if repeated_output(decoded):
                self.reason = "repetition_abort"
                return True
        return False


class MethodModel:
    def __init__(self, args: argparse.Namespace) -> None:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.args = args
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[args.dtype] if self.device.type == "cuda" else torch.float32
        print(
            f"Loading {args.model} on {self.device} "
            f"(dtype={dtype}, attention=sdpa, method={METHOD_NAME})",
            flush=True,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            device_map={"": str(self.device)},
        ).eval()
        self.processor = AutoProcessor.from_pretrained(args.model, use_fast=False)
        layer_count = len(qwen_decoder_layers(self.model))
        attention = qwen_decoder_layers(self.model)[0].self_attn
        head_count = int(
            getattr(
                attention,
                "num_heads",
                getattr(getattr(self.model.config, "text_config", None), "num_attention_heads", 0),
            )
        )
        if args.selected_heads is not None and (
            not head_count or max(args.selected_heads) >= head_count
        ):
            raise ValueError(
                f"--selected-heads contains a value outside model heads [0, {head_count - 1}]"
            )
        selected_layers = (
            list(range(1, layer_count + 1))
            if args.all_attention_layers
            else [args.attention_layer]
        )
        self.controllers = [
            MaximumChordDistanceController(
                layer_number=layer_number,
                controlled_tokens=args.controlled_tokens,
                selected_heads=args.selected_heads,
                observe_only=args.observe_only,
            )
            for layer_number in selected_layers
        ]
        feature_source = self.controllers[0]
        self.undo_patches = [] if args.disable_controller else [
            install_qwen_controller(
                self.model,
                controller,
                feature_source=None if controller is feature_source else feature_source,
            )
            for controller in self.controllers
        ]
        self.lock = threading.Lock()
        self.event_lock = threading.Lock()
        self.trajectory_compute_seconds: dict[str, float] = {}
        args.event_log.parent.mkdir(parents=True, exist_ok=True)

    def prepare(self, messages: list[dict[str, Any]]) -> tuple[Any, VisualLayout]:
        from qwen_vl_utils import process_vision_info

        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = process_vision_info(messages)
        inputs = self.processor(
            text=[prompt], images=images, videos=videos, padding=True, return_tensors="pt"
        ).to(self.device)
        prompt_length = int(inputs.input_ids.shape[-1])
        if prompt_length > self.args.max_model_len:
            raise ValueError(
                f"processed prompt has {prompt_length} tokens, "
                f"exceeding max-model-len={self.args.max_model_len}"
            )
        layout = align_visual_layout(
            inputs.input_ids[0], int(self.model.config.image_token_id), messages
        )
        return inputs, layout

    def generate(self, request: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        from transformers import StoppingCriteriaList

        raw_messages = request.get("messages")
        fingerprint = sample_fingerprint(raw_messages)
        trajectory_id = trajectory_fingerprint(raw_messages)
        requested_seed = request.get("seed")
        sample_seed = (
            int(requested_seed) % (2**31)
            if requested_seed is not None
            else (self.args.seed + int(fingerprint[:16], 16)) % (2**31)
        )
        messages = to_qwen_messages(raw_messages, self.args.max_pixels)
        max_tokens = min(
            max(1, int(request.get("max_tokens") or self.args.max_new_tokens)),
            self.args.max_new_tokens,
        )
        temperature = float(request.get("temperature", 0.0) or 0.0)
        forced_choices = request.get("forced_choices")
        if forced_choices is not None:
            if not isinstance(forced_choices, list) or not forced_choices:
                raise ValueError("forced_choices must be a non-empty list of strings")
            forced_choices = [str(choice) for choice in forced_choices]
            if len(set(forced_choices)) != len(forced_choices):
                raise ValueError("forced_choices must not contain duplicates")
        with self.lock, torch.inference_mode():
            consumed_seconds = self.trajectory_compute_seconds.get(trajectory_id, 0.0)
            remaining_seconds = max(0.0, self.args.sample_timeout_seconds - consumed_seconds)
            inputs, layout = self.prepare(messages)
            prompt_length = int(inputs.input_ids.shape[-1])
            requested_stop = request.get("stop") or []
            if isinstance(requested_stop, str):
                requested_stop = [requested_stop]
            stopping_criteria = ProtocolStoppingCriteria(
                self.processor.tokenizer,
                prompt_length,
                time.monotonic() + min(self.args.round_timeout_seconds, remaining_seconds),
                [str(value) for value in requested_stop if value],
                detect_final_answer=self.args.answer_protocol == "final-line",
            )
            for controller in self.controllers:
                if self.args.disable_controller:
                    controller.disarm()
                else:
                    controller.arm(
                        prefix_length=prompt_length,
                        layout=layout,
                        layer_count=len(qwen_decoder_layers(self.model)),
                    )
            generation_started = time.monotonic()
            forced_choice_probabilities = None
            if forced_choices is not None:
                choice_token_ids = []
                for choice in forced_choices:
                    token_ids = self.processor.tokenizer.encode(
                        choice, add_special_tokens=False
                    )
                    if len(token_ids) != 1:
                        raise ValueError(
                            f"forced choice {choice!r} must encode as exactly one token"
                        )
                    choice_token_ids.append(token_ids[0])
                outputs = self.model(**inputs, use_cache=False, logits_to_keep=1)
                choice_logits = outputs.logits[0, -1, choice_token_ids].float()
                choice_probabilities = torch.softmax(choice_logits, dim=-1)
                selected_index = int(torch.argmax(choice_logits).item())
                response = forced_choices[selected_index]
                generated_token_count = 1
                generation_stop_reason = "forced_choice"
                forced_choice_probabilities = {
                    choice: float(probability)
                    for choice, probability in zip(
                        forced_choices, choice_probabilities.detach().cpu().tolist()
                    )
                }
            else:
                generation_options: dict[str, Any] = {
                    "max_new_tokens": max_tokens,
                    "do_sample": temperature > 0.0,
                    "use_cache": True,
                    "stopping_criteria": StoppingCriteriaList([stopping_criteria]),
                }
                if temperature > 0.0:
                    torch.manual_seed(sample_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(sample_seed)
                    generation_options.update(
                        {
                            "temperature": temperature,
                            "top_p": float(request.get("top_p", 1.0) or 1.0),
                            "top_k": int(request.get("top_k", 0) or 0),
                        }
                    )
                generation = self.model.generate(**inputs, **generation_options)
                generated_ids = generation[0, prompt_length:]
                response = self.processor.tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                )
                if stopping_criteria.reason == "request_stop_string":
                    # The agent adds the closing code tag when processing a stop.
                    for stop in stopping_criteria.stop_strings:
                        response = response.partition(stop)[0]
                generated_token_count = int(generated_ids.numel())
                generation_stop_reason = stopping_criteria.reason
            generation_seconds = time.monotonic() - generation_started
            total_compute_seconds = consumed_seconds + generation_seconds
            self.trajectory_compute_seconds[trajectory_id] = total_compute_seconds
            event = {
                "timestamp": time.time(),
                "request_id": request.get("request_id"),
                "sample_fingerprint_sha256": fingerprint,
                "sampling_seed": sample_seed,
                "temperature": temperature,
                "top_p": float(request.get("top_p", 1.0) or 1.0),
                "top_k": int(request.get("top_k", 0) or 0),
                "method": METHOD_NAME,
                "method_version": METHOD_VERSION,
                "controller_disabled": self.args.disable_controller,
                "prompt_token_count": prompt_length,
                "generated_token_count": generated_token_count,
                "generation_stop_reason": generation_stop_reason,
                "forced_choice_probabilities": forced_choice_probabilities,
                "trajectory_fingerprint_sha256": trajectory_id,
                "generation_seconds": generation_seconds,
                "trajectory_generation_seconds": total_compute_seconds,
                "round_timeout_seconds": self.args.round_timeout_seconds,
                "sample_timeout_seconds": self.args.sample_timeout_seconds,
                "visual_image_count": layout.image_count,
                "triggered_by_latest_visual_return": layout.triggered,
                "controller": (
                    self.controllers[0].telemetry()
                    if len(self.controllers) == 1
                    else {
                        "mode": "all_decoder_layers",
                        "controlled_layer_count": len(self.controllers),
                        "layers": [
                            controller.telemetry() for controller in self.controllers
                        ],
                    }
                ),
            }
            for controller in self.controllers:
                controller.disarm()
        with self.event_lock, self.args.event_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        return response, event


def make_handler(runtime: MethodModel, served_name: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format: str, *_args: Any) -> None:
            return

        def send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self.send_json(
                    200, {"object": "list", "data": [{"id": served_name, "object": "model"}]}
                )
                return
            self.send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                if request.get("stream"):
                    raise ValueError("stream=true is not supported")
                request["request_id"] = uuid.uuid4().hex
                content, event = runtime.generate(request)
                payload = {
                        "id": f"chatcmpl-{request['request_id']}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": served_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": event["prompt_token_count"],
                            "completion_tokens": event["generated_token_count"],
                            "total_tokens": event["prompt_token_count"]
                            + event["generated_token_count"],
                        },
                    }
                if event["forced_choice_probabilities"] is not None:
                    payload["forced_choice_probabilities"] = event[
                        "forced_choice_probabilities"
                    ]
                self.send_json(200, payload)
            except Exception as error:
                traceback.print_exc()
                self.send_json(
                    500,
                    {"error": {"message": f"{type(error).__name__}: {error}", "type": "server_error"}},
                )

    return Handler


def run_self_tests() -> None:
    torch.manual_seed(7)
    features = {
        "I0": torch.randn(5, 8),
        "V1": torch.randn(4, 8),
        "V2": torch.randn(6, 8),
    }
    positions = {"I0": list(range(0, 5)), "V1": list(range(5, 9)), "V2": list(range(9, 15))}
    row = torch.tensor(
        [
            [0.02] * 9 + [0.30, 0.20, 0.08, 0.04, 0.02, 0.00],
            [0.03] * 9 + [0.28, 0.18, 0.09, 0.05, 0.02, 0.01],
        ],
        dtype=torch.float32,
    )
    row = row / row.sum(dim=-1, keepdim=True)
    adjusted, telemetry = redistribute_attention(row, features, positions, "V2")
    assert telemetry["applied"] and telemetry["heads_adjusted"] == 2
    assert torch.allclose(row.sum(dim=-1), adjusted.sum(dim=-1), atol=1e-6)
    assert bool((adjusted[:, :9].sum(dim=-1) > row[:, :9].sum(dim=-1)).all())
    assert bool((adjusted[:, 9:].sum(dim=-1) < row[:, 9:].sum(dim=-1)).all())
    constant = torch.full((2, 15), 1.0 / 15.0)
    unchanged, telemetry = redistribute_attention(constant, features, positions, "V2")
    assert not telemetry["applied"] and torch.equal(constant, unchanged)

    subset_adjusted, subset_telemetry = redistribute_attention(
        row, features, positions, "V2", selected_heads=(1,)
    )
    assert subset_telemetry["selected_heads_zero_indexed"] == [1]
    assert subset_telemetry["heads_selected"] == 1
    assert torch.equal(subset_adjusted[0], row[0])
    assert not torch.equal(subset_adjusted[1], row[1])

    controller = MaximumChordDistanceController(layer_number=14, controlled_tokens=2)
    controller.arm(
        prefix_length=15,
        layout=VisualLayout(groups=positions, latest="V2", triggered=True, image_count=3),
        layer_count=32,
    )
    controller.visual_features = features
    logits = torch.log(row).view(1, 2, 1, 15)
    assert controller.maybe_adjust(
        layer_index=13, raw_scores=logits, attention_mask=None, is_generation_start=True
    ) is not None
    assert controller.maybe_adjust(
        layer_index=13, raw_scores=logits, attention_mask=None, is_generation_start=False
    ) is not None
    assert controller.maybe_adjust(
        layer_index=13, raw_scores=logits, attention_mask=None, is_generation_start=False
    ) is None
    assert controller.steps_seen == 2 and controller.steps_adjusted == 2

    observer = MaximumChordDistanceController(
        layer_number=14, controlled_tokens=1, selected_heads=(0, 1), observe_only=True
    )
    observer.arm(
        prefix_length=15,
        layout=VisualLayout(groups=positions, latest="V2", triggered=True, image_count=3),
        layer_count=32,
    )
    observer.visual_features = features
    assert observer.maybe_adjust(
        layer_index=13, raw_scores=logits, attention_mask=None, is_generation_start=True
    ) is None
    assert observer.step_records[-1]["reason"] == "observe_only"
    assert len(observer.step_records[-1]["latest_visual_attention_shares"]) == 2

    nonfinite_controller = MaximumChordDistanceController(layer_number=28, controlled_tokens=1)
    nonfinite_controller.arm(
        prefix_length=15,
        layout=VisualLayout(groups=positions, latest="V2", triggered=True, image_count=3),
        layer_count=28,
    )
    nonfinite_controller.visual_features = features
    nonfinite_logits = logits.clone()
    nonfinite_logits[0, 0, 0, 0] = torch.inf
    assert nonfinite_controller.maybe_adjust(
        layer_index=27,
        raw_scores=nonfinite_logits,
        attention_mask=None,
        is_generation_start=True,
    ) is None
    assert nonfinite_controller.step_records[-1]["reason"] == "nonfinite_attention_scores"

    descriptors = [
        {"role": "user", "content": [{"type": "image", "image": "a"}]},
        {"role": "assistant", "content": "tool"},
        {"role": "user", "content": [{"type": "image", "image": "b"}]},
    ]
    layout = align_visual_layout(torch.tensor([99, 99, 1, 99, 99]), 99, descriptors)
    assert layout.groups == {"I0": [0, 1], "V1": [3, 4]} and layout.triggered
    assert trajectory_fingerprint(descriptors) == trajectory_fingerprint(
        descriptors + [{"role": "assistant", "content": "later turn"}]
    )
    print("attention_backend self-tests: PASS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--attention-layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument(
        "--all-attention-layers",
        action="store_true",
        help="Apply independent controllers at every decoder layer (search only).",
    )
    parser.add_argument(
        "--controlled-tokens",
        type=int,
        default=DEFAULT_CONTROLLED_TOKENS,
        help=(
            "Number of post-tool prediction steps to control. Set this to the "
            "per-turn generation limit to control all generated tokens."
        ),
    )
    parser.add_argument(
        "--selected-heads",
        help=(
            "Comma-separated zero-indexed attention heads to control. "
            "The default controls every head."
        ),
    )
    parser.add_argument(
        "--observe-only",
        action="store_true",
        help="Record latest-visual attention shares without modifying attention.",
    )
    parser.add_argument(
        "--disable-controller",
        action="store_true",
        help="Run the same endpoint without attention hooks for matched-control audits.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8019)
    parser.add_argument("--served-model-name", default=METHOD_NAME)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--gpu", default="0", help="CUDA device exposed inside this process")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--max-model-len", type=int, default=128000)
    parser.add_argument("--max-pixels", type=int, default=12845056)
    parser.add_argument("--max-new-tokens", type=int, default=20480)
    parser.add_argument("--round-timeout-seconds", type=int, default=120)
    parser.add_argument("--sample-timeout-seconds", type=int, default=300)
    parser.add_argument(
        "--answer-protocol",
        choices=("released", "final-line"),
        default="released",
        help="Enable final-line generation guards without changing the released default endpoint.",
    )
    parser.add_argument(
        "--event-log",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "maximum_chord_events.jsonl",
    )
    args = parser.parse_args()
    if args.selected_heads is not None:
        try:
            selected_heads = tuple(
                sorted({int(value.strip()) for value in args.selected_heads.split(",")})
            )
        except ValueError:
            parser.error("--selected-heads must be a comma-separated list of integers")
        if not selected_heads or selected_heads[0] < 0:
            parser.error("--selected-heads must contain nonnegative head indices")
        args.selected_heads = selected_heads
    if args.self_test:
        return args
    if args.model is None or not args.model.is_dir():
        parser.error("--model must name an existing checkpoint directory")
    if args.attention_layer < 1:
        parser.error("--attention-layer must use a positive one-indexed layer number")
    if args.controlled_tokens < 1:
        parser.error("--controlled-tokens must be positive")
    if args.observe_only and args.disable_controller:
        parser.error("--observe-only and --disable-controller are mutually exclusive")
    if (
        args.max_model_len < 1
        or args.max_pixels < 1
        or args.max_new_tokens < 1
        or args.round_timeout_seconds < 1
        or args.sample_timeout_seconds < 1
    ):
        parser.error("model, pixel, and generation budgets must be positive")
    return args


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_tests()
        return
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    runtime = MethodModel(args)
    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(runtime, args.served_model_name)
    )
    print(
        f"{METHOD_NAME} endpoint listening at http://{args.host}:{args.port}/v1",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for undo_patch in reversed(runtime.undo_patches):
            undo_patch()


if __name__ == "__main__":
    main()
