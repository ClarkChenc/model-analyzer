from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any


def shape_tuple(value: Any) -> tuple[int, ...]:
    if value is None:
        return tuple()
    if hasattr(value, "shape"):
        return tuple(int(dim) for dim in value.shape)
    if isinstance(value, (list, tuple)):
        return tuple(int(dim) if dim is not None else -1 for dim in value)
    return tuple()


def flatten_shapes(value: Any) -> list[tuple[int, ...]]:
    if value is None:
        return []
    if hasattr(value, "shape"):
        return [shape_tuple(value)]
    if isinstance(value, (list, tuple)):
        shapes: list[tuple[int, ...]] = []
        for item in value:
            shapes.extend(flatten_shapes(item))
        return shapes
    return []


def load_python_module(file_path: str) -> ModuleType:
    path = Path(file_path).resolve()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载模块: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
