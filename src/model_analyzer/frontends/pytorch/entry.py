from __future__ import annotations

from typing import Any

from model_analyzer.frontends.common import load_python_module


def load_pytorch_entry(entry_path: str) -> tuple[Any, tuple[Any, ...], int | None]:
    module = load_python_module(entry_path)
    if not hasattr(module, "build_model"):
        raise ValueError("PyTorch 入口文件必须提供 build_model()。")
    if not hasattr(module, "sample_inputs"):
        raise ValueError("PyTorch 入口文件必须提供 sample_inputs()。")
    model = module.build_model()
    sample_inputs = module.sample_inputs()
    if not isinstance(sample_inputs, tuple):
        sample_inputs = (sample_inputs,)
    token_count_fn = getattr(module, "token_count", None)
    tokens_per_step = token_count_fn(sample_inputs) if callable(token_count_fn) else None
    return model, sample_inputs, tokens_per_step
