from __future__ import annotations

from typing import Any, Iterable


def normalize_shape(shape: Iterable[Any] | None) -> tuple[int, ...]:
    if shape is None:
        return tuple()
    dims: list[int] = []
    for value in shape:
        if value is None:
            dims.append(-1)
        else:
            try:
                dims.append(int(value))
            except (TypeError, ValueError):
                dims.append(-1)
    return tuple(dims)


def shape_numel(shape: Iterable[Any] | None, default: int = 0) -> int:
    dims = normalize_shape(shape)
    if not dims:
        return default
    total = 1
    for dim in dims:
        if dim < 0:
            return default
        total *= dim
    return total


def estimate_tokens_per_step(
    input_shapes: list[tuple[int, ...]],
    override: int | None = None,
) -> int | None:
    if override is not None:
        return override
    if not input_shapes:
        return None
    shape = input_shapes[0]
    if len(shape) >= 2 and shape[0] > 0 and shape[1] > 0:
        return shape[0] * shape[1]
    if len(shape) == 1 and shape[0] > 0:
        return shape[0]
    elems = shape_numel(shape, default=0)
    return elems or None
