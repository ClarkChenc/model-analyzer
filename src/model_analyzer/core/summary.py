from __future__ import annotations

from model_analyzer.core.hardware import resolve_peak_tflops
from model_analyzer.core.models import AnalysisSummary, MFUResult, NodeStat, RuntimeResult


def summarise_nodes(
    framework: str,
    source: str,
    nodes: list[NodeStat],
    total_params: int,
    input_shapes: list[tuple[int, ...]],
    tokens_per_step: int | None,
) -> AnalysisSummary:
    total_flops = sum(node.flops for node in nodes)
    total_activation_elements = sum(node.activation_elements for node in nodes)
    covered_flops = sum(node.flops for node in nodes if node.covered)
    unknown_ops = [node.op_type for node in nodes if not node.covered]
    return AnalysisSummary(
        framework=framework,
        source=source,
        total_flops=total_flops,
        total_params=total_params,
        total_activation_elements=total_activation_elements,
        covered_flops=covered_flops,
        unknown_ops=sorted(set(unknown_ops)),
        nodes=nodes,
        input_shapes=input_shapes,
        tokens_per_step=tokens_per_step,
    )


def compute_mfu(
    summary: AnalysisSummary,
    runtime: RuntimeResult,
    dtype: str,
    gpu: str | None = None,
    peak_tflops: float | None = None,
    hardware_table: dict[str, dict[str, float]] | None = None,
) -> MFUResult:
    if not runtime.tokens_per_second or runtime.tokens_per_second <= 0:
        raise ValueError("需要有效的 tokens_per_second 才能计算 MFU。")
    flops_per_token = summary.flops_per_token
    if not flops_per_token or flops_per_token <= 0:
        raise ValueError("需要有效的 flops_per_token 才能计算 MFU。")
    peak = resolve_peak_tflops(
        gpu=gpu,
        dtype=dtype,
        peak_tflops=peak_tflops,
        hardware_table=hardware_table,
    )
    achieved_tflops = runtime.tokens_per_second * flops_per_token / 1e12
    return MFUResult(
        gpu=gpu,
        dtype=dtype,
        peak_tflops=peak,
        achieved_tflops=achieved_tflops,
        model_flops_per_token=flops_per_token,
        tokens_per_second=runtime.tokens_per_second,
        mfu=achieved_tflops / peak,
    )
