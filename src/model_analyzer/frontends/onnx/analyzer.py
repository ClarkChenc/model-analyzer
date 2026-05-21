from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from model_analyzer.core import (
    NodeStat,
    RuntimeResult,
    conv_flops,
    elementwise_flops,
    estimate_tokens_per_step,
    matmul_flops,
    mha_flops,
    shape_numel,
    summarise_nodes,
)
from model_analyzer.registry.ops import ONNX_ELEMENTWISE_OP_FACTORS


def _onnx_value_shape(value_info: Any) -> tuple[int, ...]:
    dims = []
    tensor_type = value_info.type.tensor_type
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(dim.dim_value)
        else:
            dims.append(-1)
    return tuple(int(dim) for dim in dims)


def analyze(model_path: str, tokens_per_step: int | None = None):
    try:
        import onnx
        from onnx import shape_inference
    except ImportError as exc:
        raise RuntimeError("需要安装 ONNX 依赖：pip install .[onnx]") from exc

    model = onnx.load(model_path)
    try:
        model = shape_inference.infer_shapes(model)
    except Exception:
        pass

    initializer_map = {item.name: tuple(item.dims) for item in model.graph.initializer}
    value_map: dict[str, tuple[int, ...]] = {}
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        value_map[value.name] = _onnx_value_shape(value)

    nodes: list[NodeStat] = []
    total_params = sum(shape_numel(shape, default=0) for shape in initializer_map.values())
    input_shapes = [value_map[item.name] for item in model.graph.input if item.name not in initializer_map]
    inferred_tokens = estimate_tokens_per_step(input_shapes, override=tokens_per_step)

    for node in model.graph.node:
        inputs = [value_map.get(name, initializer_map.get(name, tuple())) for name in node.input]
        outputs = [value_map.get(name, tuple()) for name in node.output]
        output_shape = outputs[0] if outputs else tuple()
        params = sum(shape_numel(initializer_map.get(name, tuple()), default=0) for name in node.input if name in initializer_map)
        flops = 0
        covered = True
        note = ""

        if node.op_type in {"Gemm", "MatMul"}:
            left_shape = inputs[0] if len(inputs) > 0 else tuple()
            right_shape = inputs[1] if len(inputs) > 1 else tuple()
            flops = matmul_flops(left_shape, right_shape, output_shape)
        elif node.op_type == "Conv":
            weight_shape = inputs[1] if len(inputs) > 1 else tuple()
            in_channels = weight_shape[1] if len(weight_shape) > 1 else 0
            kernel_shape = weight_shape[2:] if len(weight_shape) > 2 else tuple()
            flops = conv_flops(output_shape, in_channels=in_channels, kernel_shape=kernel_shape)
        elif node.op_type in ONNX_ELEMENTWISE_OP_FACTORS:
            flops = elementwise_flops(output_shape, factor=ONNX_ELEMENTWISE_OP_FACTORS[node.op_type])
        elif node.op_type == "Attention":
            shape = inputs[0] if inputs else tuple()
            if len(shape) == 3:
                batch_size, sequence_length, embed_dim = shape
                num_heads = 1
                for attr in node.attribute:
                    if attr.name == "num_heads":
                        num_heads = attr.i
                        break
                flops = mha_flops(batch_size, sequence_length, embed_dim, num_heads)
        else:
            covered = False
            note = "尚未实现 ONNX 算子 FLOPs 规则。"

        nodes.append(
            NodeStat(
                name=node.name or "/".join(node.output),
                op_type=node.op_type,
                input_shapes=inputs,
                output_shapes=outputs,
                flops=flops,
                activation_elements=sum(shape_numel(shape, default=0) for shape in outputs),
                params=params,
                covered=covered,
                note=note,
            )
        )

    return summarise_nodes(
        framework="onnx",
        source=str(Path(model_path).resolve()),
        nodes=nodes,
        total_params=total_params,
        input_shapes=input_shapes,
        tokens_per_step=inferred_tokens,
    )


def benchmark(
    model_path: str,
    warmup_steps: int = 5,
    measured_steps: int = 20,
    tokens_per_step: int | None = None,
) -> RuntimeResult:
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import shape_inference
    except ImportError as exc:
        raise RuntimeError("需要安装 ONNX 运行时依赖：pip install .[onnx]") from exc

    model = onnx.load(model_path)
    try:
        model = shape_inference.infer_shapes(model)
    except Exception:
        pass

    initializer_names = {item.name for item in model.graph.initializer}
    value_map: dict[str, tuple[int, ...]] = {}
    for value in list(model.graph.input) + list(model.graph.value_info):
        value_map[value.name] = _onnx_value_shape(value)

    session = ort.InferenceSession(str(Path(model_path).resolve()), providers=["CPUExecutionProvider"])
    feed_dict: dict[str, Any] = {}
    input_shapes: list[tuple[int, ...]] = []
    for input_meta in session.get_inputs():
        if input_meta.name in initializer_names:
            continue
        shape = value_map.get(input_meta.name, tuple())
        normalized = tuple(1 if dim < 0 else dim for dim in shape)
        if not normalized:
            normalized = (1, 1)
        input_shapes.append(normalized)
        dtype = str(input_meta.type)
        if "int64" in dtype:
            feed_dict[input_meta.name] = np.zeros(normalized, dtype=np.int64)
        elif "int32" in dtype:
            feed_dict[input_meta.name] = np.zeros(normalized, dtype=np.int32)
        else:
            feed_dict[input_meta.name] = np.random.randn(*normalized).astype(np.float32)

    inferred_tokens = estimate_tokens_per_step(input_shapes, override=tokens_per_step)
    for _ in range(warmup_steps):
        session.run(None, feed_dict)

    started = time.perf_counter()
    for _ in range(measured_steps):
        session.run(None, feed_dict)
    elapsed = time.perf_counter() - started
    steps_per_second = measured_steps / elapsed if elapsed else 0.0
    avg_latency_ms = (elapsed / measured_steps) * 1000 if measured_steps else 0.0
    tokens_per_second = steps_per_second * inferred_tokens if inferred_tokens else None

    return RuntimeResult(
        framework="onnx",
        source=str(Path(model_path).resolve()),
        device="cpu",
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        avg_latency_ms=avg_latency_ms,
        steps_per_second=steps_per_second,
        tokens_per_step=inferred_tokens,
        tokens_per_second=tokens_per_second,
    )
