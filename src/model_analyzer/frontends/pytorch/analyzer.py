from __future__ import annotations

import operator
import time
from pathlib import Path
from typing import Any

from model_analyzer.core import (
    NodeStat,
    RuntimeResult,
    conv_flops,
    elementwise_flops,
    estimate_tokens_per_step,
    linear_flops,
    matmul_flops,
    mha_flops,
    residual_add_flops,
    shape_numel,
    summarise_nodes,
    transformer_encoder_layer_flops,
)
from model_analyzer.frontends.common import flatten_shapes, shape_tuple
from model_analyzer.frontends.pytorch.entry import load_pytorch_entry
from model_analyzer.registry.ops import get_elementwise_factor


def _activation_name(module: Any) -> str:
    activation = getattr(module, "activation", None)
    if activation is None:
        return "relu"
    return getattr(activation, "__name__", str(activation))


def analyze(entry_path: str, tokens_per_step: int | None = None):
    try:
        import torch.nn as nn
        from torch.fx import symbolic_trace
        from torch.fx.passes.shape_prop import ShapeProp
    except ImportError as exc:
        raise RuntimeError("需要安装 PyTorch 依赖：pip install .[pytorch]") from exc

    model, sample_inputs, declared_tokens = load_pytorch_entry(entry_path)
    model.eval()
    graph_module = symbolic_trace(model)
    ShapeProp(graph_module).propagate(*sample_inputs)

    modules = dict(graph_module.named_modules())
    nodes: list[NodeStat] = []
    input_shapes = [shape_tuple(item) for item in sample_inputs if hasattr(item, "shape")]
    total_params = sum(parameter.numel() for parameter in model.parameters())
    inferred_tokens = estimate_tokens_per_step(input_shapes, override=tokens_per_step or declared_tokens)

    def output_shapes(node: Any) -> list[tuple[int, ...]]:
        tensor_meta = node.meta.get("tensor_meta")
        if tensor_meta is None:
            return []
        if hasattr(tensor_meta, "shape"):
            return [shape_tuple(tensor_meta.shape)]
        if isinstance(tensor_meta, (list, tuple)):
            return [shape_tuple(meta.shape) for meta in tensor_meta if hasattr(meta, "shape")]
        return []

    def input_arg_shapes(node: Any) -> list[tuple[int, ...]]:
        shapes: list[tuple[int, ...]] = []
        for arg in node.args:
            if hasattr(arg, "meta"):
                shapes.extend(output_shapes(arg))
        return shapes

    def make_stat(
        node: Any,
        op_type: str,
        flops: int,
        params: int = 0,
        covered: bool = True,
        note: str = "",
    ) -> NodeStat:
        outputs = output_shapes(node)
        return NodeStat(
            name=str(node.target),
            op_type=op_type,
            input_shapes=input_arg_shapes(node),
            output_shapes=outputs,
            flops=flops,
            activation_elements=sum(shape_numel(shape, default=0) for shape in outputs),
            params=params,
            covered=covered,
            note=note,
        )

    for node in graph_module.graph.nodes:
        if node.op == "output":
            continue
        if node.op == "call_module":
            module = modules[str(node.target)]
            params = sum(parameter.numel() for parameter in module.parameters(recurse=False))
            outputs = output_shapes(node)
            output_shape = outputs[0] if outputs else tuple()
            inputs = input_arg_shapes(node)
            input_shape = inputs[0] if inputs else tuple()
            if isinstance(module, nn.Linear):
                nodes.append(make_stat(node, "Linear", linear_flops(input_shape, module.out_features), params=params))
            elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                nodes.append(
                    make_stat(
                        node,
                        type(module).__name__,
                        conv_flops(output_shape, module.in_channels, module.kernel_size, module.groups),
                        params=params,
                    )
                )
            elif isinstance(module, nn.Embedding):
                nodes.append(make_stat(node, "Embedding", 0, params=params, note="Embedding 查表默认不计 FLOPs。"))
            elif isinstance(module, nn.LayerNorm):
                nodes.append(
                    make_stat(
                        node,
                        "LayerNorm",
                        elementwise_flops(output_shape, factor=get_elementwise_factor("layer_norm", default=5)),
                        params=params,
                    )
                )
            elif isinstance(module, nn.MultiheadAttention):
                batch_first = getattr(module, "batch_first", False)
                if len(input_shape) == 3:
                    if batch_first:
                        batch_size, sequence_length, embed_dim = input_shape
                    else:
                        sequence_length, batch_size, embed_dim = input_shape
                else:
                    batch_size = sequence_length = embed_dim = 0
                nodes.append(
                    make_stat(
                        node,
                        "MultiheadAttention",
                        mha_flops(batch_size, sequence_length, embed_dim, module.num_heads),
                        params=params,
                    )
                )
            elif isinstance(module, nn.TransformerEncoderLayer):
                params = sum(parameter.numel() for parameter in module.parameters())
                batch_first = getattr(module.self_attn, "batch_first", False)
                if len(input_shape) == 3:
                    if batch_first:
                        batch_size, sequence_length, embed_dim = input_shape
                    else:
                        sequence_length, batch_size, embed_dim = input_shape
                else:
                    batch_size = sequence_length = embed_dim = 0
                ff_hidden_dim = getattr(module.linear1, "out_features", 0)
                nodes.append(
                    make_stat(
                        node,
                        "TransformerEncoderLayer",
                        transformer_encoder_layer_flops(
                            batch_size=batch_size,
                            sequence_length=sequence_length,
                            embed_dim=embed_dim,
                            num_heads=module.self_attn.num_heads,
                            ff_hidden_dim=ff_hidden_dim,
                            activation=_activation_name(module),
                        ),
                        params=params,
                    )
                )
            elif isinstance(module, nn.GELU):
                nodes.append(
                    make_stat(
                        node,
                        "GELU",
                        elementwise_flops(output_shape, factor=get_elementwise_factor("gelu", default=6)),
                        params=params,
                    )
                )
            elif isinstance(module, nn.SiLU):
                nodes.append(
                    make_stat(
                        node,
                        "SiLU",
                        elementwise_flops(output_shape, factor=get_elementwise_factor("silu", default=4)),
                        params=params,
                    )
                )
            elif isinstance(module, nn.ReLU):
                nodes.append(
                    make_stat(
                        node,
                        "ReLU",
                        elementwise_flops(output_shape, factor=get_elementwise_factor("relu", default=1)),
                        params=params,
                    )
                )
            else:
                nodes.append(make_stat(node, type(module).__name__, 0, params=params, covered=False, note="尚未实现模块级 FLOPs 规则。"))
        elif node.op == "call_function":
            target_name = getattr(node.target, "__name__", str(node.target))
            inputs = input_arg_shapes(node)
            outputs = output_shapes(node)
            if target_name in {"matmul", "mm", "bmm"} or node.target in {operator.matmul}:
                left_shape = inputs[0] if len(inputs) > 0 else tuple()
                right_shape = inputs[1] if len(inputs) > 1 else tuple()
                output_shape = outputs[0] if outputs else tuple()
                nodes.append(make_stat(node, "MatMul", matmul_flops(left_shape, right_shape, output_shape)))
            elif target_name in {"softmax"}:
                nodes.append(
                    make_stat(
                        node,
                        "Softmax",
                        elementwise_flops(outputs[0] if outputs else tuple(), factor=get_elementwise_factor("softmax", default=5)),
                    )
                )
            elif target_name in {"gelu"}:
                nodes.append(
                    make_stat(
                        node,
                        "GELU",
                        elementwise_flops(outputs[0] if outputs else tuple(), factor=get_elementwise_factor("gelu", default=6)),
                    )
                )
            elif target_name in {"relu"}:
                nodes.append(
                    make_stat(
                        node,
                        "ReLU",
                        elementwise_flops(outputs[0] if outputs else tuple(), factor=get_elementwise_factor("relu", default=1)),
                    )
                )
            elif target_name in {"silu"}:
                nodes.append(
                    make_stat(
                        node,
                        "SiLU",
                        elementwise_flops(outputs[0] if outputs else tuple(), factor=get_elementwise_factor("silu", default=4)),
                    )
                )
            elif node.target in {operator.add} or target_name in {"add"}:
                nodes.append(make_stat(node, "ResidualAdd", residual_add_flops(outputs[0] if outputs else tuple(), count=1)))
            elif node.target in {operator.getitem} or target_name in {"getitem"}:
                nodes.append(make_stat(node, "GetItem", 0, covered=True, note="元组解包，不计 FLOPs。"))
            else:
                nodes.append(make_stat(node, target_name, 0, covered=False, note="尚未实现函数级 FLOPs 规则。"))
        elif node.op == "call_method":
            outputs = output_shapes(node)
            inputs = input_arg_shapes(node)
            if str(node.target) in {"matmul", "mm", "bmm"}:
                left_shape = inputs[0] if len(inputs) > 0 else tuple()
                right_shape = inputs[1] if len(inputs) > 1 else tuple()
                output_shape = outputs[0] if outputs else tuple()
                nodes.append(make_stat(node, "MatMul", matmul_flops(left_shape, right_shape, output_shape)))
            else:
                nodes.append(make_stat(node, str(node.target), 0, covered=False, note="尚未实现方法级 FLOPs 规则。"))
        elif node.op in {"placeholder", "get_attr"}:
            continue
        else:
            nodes.append(make_stat(node, node.op, 0, covered=False, note="未知 FX 节点类型。"))

    return summarise_nodes(
        framework="pytorch",
        source=str(Path(entry_path).resolve()),
        nodes=nodes,
        total_params=total_params,
        input_shapes=input_shapes,
        tokens_per_step=inferred_tokens,
    )


def benchmark(
    entry_path: str,
    device: str = "cpu",
    warmup_steps: int = 5,
    measured_steps: int = 20,
    dtype: str = "fp32",
    tokens_per_step: int | None = None,
) -> RuntimeResult:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("需要安装 PyTorch 依赖：pip install .[pytorch]") from exc

    model, sample_inputs, declared_tokens = load_pytorch_entry(entry_path)
    model.eval()
    device_obj = torch.device(device)
    model.to(device_obj)

    dtype_map = {
        "fp32": torch.float32,
        "tf32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    tensor_dtype = dtype_map.get(dtype.lower(), torch.float32)

    moved_inputs: list[Any] = []
    for item in sample_inputs:
        if hasattr(item, "to"):
            if getattr(item, "is_floating_point", lambda: False)():
                moved_inputs.append(item.to(device=device_obj, dtype=tensor_dtype))
            else:
                moved_inputs.append(item.to(device=device_obj))
        else:
            moved_inputs.append(item)
    sample_inputs = tuple(moved_inputs)
    inferred_tokens = tokens_per_step or declared_tokens or estimate_tokens_per_step(flatten_shapes(sample_inputs))

    def _sync() -> None:
        if device_obj.type == "cuda":
            torch.cuda.synchronize(device_obj)

    with torch.inference_mode():
        for _ in range(warmup_steps):
            model(*sample_inputs)
        _sync()
        started = time.perf_counter()
        for _ in range(measured_steps):
            model(*sample_inputs)
        _sync()
    elapsed = time.perf_counter() - started
    steps_per_second = measured_steps / elapsed if elapsed else 0.0
    avg_latency_ms = (elapsed / measured_steps) * 1000 if measured_steps else 0.0
    tokens_per_second = steps_per_second * inferred_tokens if inferred_tokens else None

    return RuntimeResult(
        framework="pytorch",
        source=str(Path(entry_path).resolve()),
        device=device,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        avg_latency_ms=avg_latency_ms,
        steps_per_second=steps_per_second,
        tokens_per_step=inferred_tokens,
        tokens_per_second=tokens_per_second,
    )
