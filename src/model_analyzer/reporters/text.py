from __future__ import annotations

from model_analyzer.core import AnalysisSummary, MFUResult, RuntimeResult


def _format_number(value: int | float | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.4f}"


def _format_flops(value: int | float | None) -> str:
    if value is None:
        return "-"
    exact = _format_number(value)
    gflops = float(value) / 1e9
    return f"{gflops:,.4f} GFLOPs ({exact} FLOPs)"


def render_summary(summary: AnalysisSummary) -> str:
    lines = [
        f"framework            : {summary.framework}",
        f"source               : {summary.source}",
        f"input_shapes         : {summary.input_shapes}",
        f"total_flops          : {_format_flops(summary.total_flops)}",
        f"flops_per_token      : {_format_flops(summary.flops_per_token)}",
        f"total_params         : {_format_number(summary.total_params)}",
        f"activation_elements  : {_format_number(summary.total_activation_elements)}",
        f"coverage_ratio       : {summary.coverage_ratio:.2%}",
        f"unknown_ops          : {', '.join(summary.unknown_ops) if summary.unknown_ops else '-'}",
        "",
        "Top nodes by FLOPs:",
    ]
    ranked = sorted(summary.nodes, key=lambda item: item.flops, reverse=True)[:10]
    if not ranked:
        lines.append("  (no nodes)")
    else:
        for node in ranked:
            lines.append(
                f"  - {node.op_type:<20} flops={_format_flops(node.flops)} "
                f"outputs={node.output_shapes or '-'} covered={node.covered}"
            )
    return "\n".join(lines)


def render_runtime(runtime: RuntimeResult) -> str:
    return "\n".join(
        [
            f"framework            : {runtime.framework}",
            f"source               : {runtime.source}",
            f"device               : {runtime.device}",
            f"warmup_steps         : {runtime.warmup_steps}",
            f"measured_steps       : {runtime.measured_steps}",
            f"avg_latency_ms       : {_format_number(runtime.avg_latency_ms)}",
            f"steps_per_second     : {_format_number(runtime.steps_per_second)}",
            f"tokens_per_step      : {_format_number(runtime.tokens_per_step)}",
            f"tokens_per_second    : {_format_number(runtime.tokens_per_second)}",
        ]
    )


def render_mfu(mfu: MFUResult) -> str:
    return "\n".join(
        [
            f"gpu                  : {mfu.gpu or '-'}",
            f"dtype                : {mfu.dtype}",
            f"peak_tflops          : {_format_number(mfu.peak_tflops)}",
            f"achieved_tflops      : {_format_number(mfu.achieved_tflops)}",
            f"model_flops_per_token: {_format_flops(mfu.model_flops_per_token)}",
            f"tokens_per_second    : {_format_number(mfu.tokens_per_second)}",
            f"mfu                  : {mfu.mfu:.4%}",
        ]
    )
