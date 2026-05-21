from __future__ import annotations


GPU_PEAK_TFLOPS_REGISTRY: dict[str, dict[str, float]] = {
    "a100": {"fp32": 19.5, "tf32": 156.0, "fp16": 312.0, "bf16": 312.0},
    "h100": {"fp32": 67.0, "tf32": 495.0, "fp16": 989.0, "bf16": 989.0, "fp8": 1979.0},
    "rtx4090": {"fp32": 82.6, "tf32": 82.6, "fp16": 330.0, "bf16": 330.0},
}


def get_hardware_registry() -> dict[str, dict[str, float]]:
    return GPU_PEAK_TFLOPS_REGISTRY
