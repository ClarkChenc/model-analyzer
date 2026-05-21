from __future__ import annotations

from model_analyzer.analyzers.flops import run_flops
from model_analyzer.analyzers.runtime import run_runtime
from model_analyzer.core import compute_mfu


def run_mfu(
    framework: str,
    entry: str | None = None,
    model: str | None = None,
    device: str = "cpu",
    warmup_steps: int = 5,
    measured_steps: int = 20,
    dtype: str = "fp32",
    tokens_per_step: int | None = None,
    gpu: str | None = None,
    peak_tflops: float | None = None,
):
    summary = run_flops(
        framework=framework,
        entry=entry,
        model=model,
        tokens_per_step=tokens_per_step,
    )
    runtime = run_runtime(
        framework=framework,
        entry=entry,
        model=model,
        device=device,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        dtype=dtype,
        tokens_per_step=tokens_per_step,
    )
    mfu = compute_mfu(summary, runtime, dtype=dtype, gpu=gpu, peak_tflops=peak_tflops)
    return summary, runtime, mfu
