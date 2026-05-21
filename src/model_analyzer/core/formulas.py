from __future__ import annotations

from typing import Iterable

from model_analyzer.core.utils import shape_numel


def linear_flops(input_shape: tuple[int, ...], out_features: int) -> int:
    if not input_shape or len(input_shape) < 1 or input_shape[-1] < 0:
        return 0
    batch_tokens = shape_numel(input_shape[:-1], default=0) or 1
    return 2 * batch_tokens * input_shape[-1] * out_features


def matmul_flops(
    left_shape: tuple[int, ...],
    right_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
) -> int:
    if not left_shape or not right_shape or not output_shape:
        return 0
    if left_shape[-1] < 0 or right_shape[-1] < 0 or right_shape[-2] < 0:
        return 0
    output_elems = shape_numel(output_shape, default=0)
    if output_elems == 0:
        return 0
    k_dim = left_shape[-1]
    return 2 * output_elems * k_dim


def conv_flops(
    output_shape: tuple[int, ...],
    in_channels: int,
    kernel_shape: Iterable[int],
    groups: int = 1,
) -> int:
    output_elems = shape_numel(output_shape, default=0)
    if output_elems == 0:
        return 0
    kernel_mul = max(in_channels // max(groups, 1), 1)
    for dim in kernel_shape:
        kernel_mul *= dim
    return 2 * output_elems * kernel_mul


def elementwise_flops(output_shape: tuple[int, ...], factor: int = 1) -> int:
    return factor * shape_numel(output_shape, default=0)


def residual_add_flops(output_shape: tuple[int, ...], count: int = 1) -> int:
    return count * shape_numel(output_shape, default=0)


def attention_projection_flops(tokens: int, input_dim: int, output_dim: int) -> int:
    if min(tokens, input_dim, output_dim) <= 0:
        return 0
    return 2 * tokens * input_dim * output_dim


def mha_flops(
    batch_size: int,
    sequence_length: int,
    embed_dim: int,
    num_heads: int,
    kv_sequence_length: int | None = None,
    use_output_projection: bool = True,
) -> int:
    if min(batch_size, sequence_length, embed_dim, num_heads) <= 0:
        return 0
    kv_sequence_length = kv_sequence_length or sequence_length
    if kv_sequence_length <= 0:
        return 0
    head_dim = embed_dim // num_heads
    query_tokens = batch_size * sequence_length
    kv_tokens = batch_size * kv_sequence_length
    query_projection = attention_projection_flops(query_tokens, embed_dim, embed_dim)
    key_projection = attention_projection_flops(kv_tokens, embed_dim, embed_dim)
    value_projection = attention_projection_flops(kv_tokens, embed_dim, embed_dim)
    attention_scores = 2 * batch_size * num_heads * sequence_length * kv_sequence_length * head_dim
    attention_mix = attention_scores
    softmax = 5 * batch_size * num_heads * sequence_length * kv_sequence_length
    output_projection = attention_projection_flops(query_tokens, embed_dim, embed_dim) if use_output_projection else 0
    return (
        query_projection
        + key_projection
        + value_projection
        + attention_scores
        + attention_mix
        + softmax
        + output_projection
    )


def transformer_encoder_layer_flops(
    batch_size: int,
    sequence_length: int,
    embed_dim: int,
    num_heads: int,
    ff_hidden_dim: int,
    activation: str = "relu",
) -> int:
    if min(batch_size, sequence_length, embed_dim, num_heads, ff_hidden_dim) <= 0:
        return 0
    output_shape = (batch_size, sequence_length, embed_dim)
    ff_shape = (batch_size, sequence_length, ff_hidden_dim)
    attention_total = mha_flops(batch_size, sequence_length, embed_dim, num_heads)
    norm_total = elementwise_flops(output_shape, factor=5) * 2
    residual_total = residual_add_flops(output_shape, count=2)
    ff_linear_total = linear_flops(output_shape, ff_hidden_dim) + linear_flops(ff_shape, embed_dim)
    activation_factor = 6 if activation.lower() == "gelu" else 1
    ff_activation_total = elementwise_flops(ff_shape, factor=activation_factor)
    return attention_total + norm_total + residual_total + ff_linear_total + ff_activation_total
