from __future__ import annotations

from model_analyzer.registry.hardware import get_hardware_registry


DEFAULT_GPU_PEAK_TFLOPS = get_hardware_registry()


def resolve_peak_tflops(
    gpu: str | None,
    dtype: str,
    peak_tflops: float | None = None,
    hardware_table: dict[str, dict[str, float]] | None = None,
) -> float:
    if peak_tflops is not None:
        return peak_tflops
    if not gpu:
        raise ValueError("未提供 peak_tflops，也未指定 gpu。")
    table = (hardware_table or DEFAULT_GPU_PEAK_TFLOPS).get(gpu.lower())
    if not table:
        raise ValueError(f"未知 GPU 型号: {gpu}")
    try:
        return table[dtype.lower()]
    except KeyError as exc:
        supported = ", ".join(sorted(table))
        raise ValueError(f"{gpu} 不支持 dtype={dtype}，可选: {supported}") from exc
