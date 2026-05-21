from __future__ import annotations

from model_analyzer.frontends import benchmark_onnx, benchmark_pytorch


def run_runtime(
    framework: str,
    entry: str | None = None,
    model: str | None = None,
    device: str = "cpu",
    warmup_steps: int = 5,
    measured_steps: int = 20,
    dtype: str = "fp32",
    tokens_per_step: int | None = None,
):
    if framework == "pytorch":
        if not entry:
            raise ValueError("PyTorch 模式下必须提供 entry。")
        return benchmark_pytorch(
            entry,
            device=device,
            warmup_steps=warmup_steps,
            measured_steps=measured_steps,
            dtype=dtype,
            tokens_per_step=tokens_per_step,
        )
    if not model:
        raise ValueError("ONNX 模式下必须提供 model。")
    return benchmark_onnx(
        model,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        tokens_per_step=tokens_per_step,
    )
