from __future__ import annotations

from model_analyzer.frontends import analyze_onnx, analyze_pytorch


def run_flops(
    framework: str,
    entry: str | None = None,
    model: str | None = None,
    tokens_per_step: int | None = None,
):
    if framework == "pytorch":
        if not entry:
            raise ValueError("PyTorch 模式下必须提供 entry。")
        return analyze_pytorch(entry, tokens_per_step=tokens_per_step)
    if not model:
        raise ValueError("ONNX 模式下必须提供 model。")
    return analyze_onnx(model, tokens_per_step=tokens_per_step)
