from __future__ import annotations

import argparse
from pathlib import Path

from model_analyzer.analyzers import run_flops, run_mfu, run_runtime
from model_analyzer.reporters import render_json, render_mfu, render_runtime, render_summary
from model_analyzer.tools import analyze_onnx_with_onnx_tool


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--framework", choices=["pytorch", "onnx"], required=True, help="模型来源框架。")
    parser.add_argument("--entry", help="PyTorch 入口 Python 文件，需提供 build_model()/sample_inputs()。")
    parser.add_argument("--model", help="ONNX 模型文件路径。")
    parser.add_argument("--tokens-per-step", type=int, help="显式指定每步 token 数，覆盖自动推断。")
    parser.add_argument("--json", action="store_true", help="输出 JSON。")


def _resolve_source(args: argparse.Namespace) -> str:
    if args.framework == "pytorch":
        if not args.entry:
            raise SystemExit("PyTorch 模式下必须提供 --entry。")
        return str(Path(args.entry).resolve())
    if not args.model:
        raise SystemExit("ONNX 模式下必须提供 --model。")
    return str(Path(args.model).resolve())


def _parse_named_shapes(values: list[str] | None) -> dict[str, tuple[int, ...]]:
    if not values:
        return {}
    dynamic_shapes: dict[str, tuple[int, ...]] = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"无效的 --input-shape 格式: {item}，应为 name=dim1,dim2,...")
        name, raw_shape = item.split("=", 1)
        dims = tuple(int(part.strip()) for part in raw_shape.split(",") if part.strip())
        if not name.strip() or not dims:
            raise SystemExit(f"无效的 --input-shape 格式: {item}，应为 name=dim1,dim2,...")
        dynamic_shapes[name.strip()] = dims
    return dynamic_shapes


def _run_flops(args: argparse.Namespace) -> int:
    _resolve_source(args)
    summary = run_flops(
        framework=args.framework,
        entry=args.entry,
        model=args.model,
        tokens_per_step=args.tokens_per_step,
    )
    if args.json:
        print(render_json(summary.to_dict()))
    else:
        print(render_summary(summary))
    return 0


def _run_onnx_tool_flops(args: argparse.Namespace) -> int:
    model_path = str(Path(args.model).resolve())
    summary = analyze_onnx_with_onnx_tool(
        model_path,
        tokens_per_step=args.tokens_per_step,
        dynamic_shapes=_parse_named_shapes(args.input_shape),
    )
    if args.json:
        print(render_json(summary.to_dict()))
    else:
        print(render_summary(summary))
    return 0


def _run_bench(args: argparse.Namespace) -> int:
    _resolve_source(args)
    runtime = run_runtime(
        framework=args.framework,
        entry=args.entry,
        model=args.model,
        device=args.device,
        warmup_steps=args.warmup,
        measured_steps=args.steps,
        dtype=args.dtype,
        tokens_per_step=args.tokens_per_step,
    )
    if args.json:
        print(render_json(runtime.to_dict()))
    else:
        print(render_runtime(runtime))
    return 0


def _run_mfu(args: argparse.Namespace) -> int:
    _resolve_source(args)
    summary, runtime, mfu = run_mfu(
        framework=args.framework,
        entry=args.entry,
        model=args.model,
        device=args.device,
        warmup_steps=args.warmup,
        measured_steps=args.steps,
        dtype=args.dtype,
        tokens_per_step=args.tokens_per_step,
        gpu=args.gpu,
        peak_tflops=args.peak_tflops,
    )
    if args.json:
        payload = {
            "summary": summary.to_dict(),
            "runtime": runtime.to_dict(),
            "mfu": mfu.to_dict(),
        }
        print(render_json(payload))
    else:
        print(render_summary(summary))
        print("")
        print(render_runtime(runtime))
        print("")
        print(render_mfu(mfu))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-analyzer",
        description="Estimate FLOPs, activations, throughput, and MFU for PyTorch and ONNX models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    flops_parser = subparsers.add_parser("flops", help="执行静态复杂度分析。")
    _add_common_model_args(flops_parser)
    flops_parser.set_defaults(handler=_run_flops)

    onnx_tool_parser = subparsers.add_parser("onnx-tool-flops", help="使用 onnx-tool 执行 ONNX FLOPs 分析。")
    onnx_tool_parser.add_argument("--model", required=True, help="ONNX 模型文件路径。")
    onnx_tool_parser.add_argument("--tokens-per-step", type=int, help="显式指定每步 token 数，覆盖自动推断。")
    onnx_tool_parser.add_argument(
        "--input-shape",
        action="append",
        help="为动态输入显式指定 shape，格式为 name=dim1,dim2,...；可重复传入。",
    )
    onnx_tool_parser.add_argument("--json", action="store_true", help="输出 JSON。")
    onnx_tool_parser.set_defaults(handler=_run_onnx_tool_flops)

    bench_parser = subparsers.add_parser("bench", help="执行运行时基准测试。")
    _add_common_model_args(bench_parser)
    bench_parser.add_argument("--device", default="cpu", help="PyTorch 运行设备，如 cpu 或 cuda。")
    bench_parser.add_argument("--warmup", type=int, default=5, help="预热轮数。")
    bench_parser.add_argument("--steps", type=int, default=20, help="正式测量轮数。")
    bench_parser.add_argument("--dtype", default="fp32", choices=["fp32", "tf32", "fp16", "bf16"], help="运行与 MFU 口径的 dtype。")
    bench_parser.set_defaults(handler=_run_bench)

    mfu_parser = subparsers.add_parser("mfu", help="结合静态分析和吞吐计算 MFU。")
    _add_common_model_args(mfu_parser)
    mfu_parser.add_argument("--device", default="cpu", help="PyTorch 运行设备，如 cpu 或 cuda。")
    mfu_parser.add_argument("--warmup", type=int, default=5, help="预热轮数。")
    mfu_parser.add_argument("--steps", type=int, default=20, help="正式测量轮数。")
    mfu_parser.add_argument("--dtype", default="fp32", choices=["fp32", "tf32", "fp16", "bf16"], help="MFU 采用的 dtype。")
    mfu_parser.add_argument("--gpu", help="预置 GPU 名称，如 a100、h100、rtx4090。")
    mfu_parser.add_argument("--peak-tflops", type=float, help="显式指定硬件理论峰值 TFLOPS，优先级高于 --gpu。")
    mfu_parser.set_defaults(handler=_run_mfu)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
