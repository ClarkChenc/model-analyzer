from __future__ import annotations

from pathlib import Path
from typing import Any

from model_analyzer.core import NodeStat, estimate_tokens_per_step, shape_numel, summarise_nodes
from model_analyzer.core.utils import normalize_shape


def _normalize_onnx_tool_shape(shape: Any) -> tuple[int, ...]:
    return normalize_shape(shape)


def _apply_dynamic_shapes_to_model(model: Any, dynamic_shapes: dict[str, tuple[int, ...]] | None) -> None:
    if not dynamic_shapes:
        return
    for value_info in model.graph.input:
        if value_info.name not in dynamic_shapes:
            continue
        dims = dynamic_shapes[value_info.name]
        tensor_shape = value_info.type.tensor_type.shape.dim
        del tensor_shape[:]
        for dim in dims:
            shape_dim = tensor_shape.add()
            shape_dim.dim_value = int(dim)


def _normalize_graph_tensor_shapes(graph: Any) -> None:
    for tensor in graph.tensormap.values():
        shape = _normalize_onnx_tool_shape(tensor.get_shape())
        tensor.shape = [1 if dim <= 0 else dim for dim in shape]


def _patch_onnx_tool_for_missing_external_data(onnx_module: Any, onnx_tool_module: Any) -> None:
    tensor_module = onnx_tool_module.tensor
    tensor_class = tensor_module.Tensor
    if getattr(tensor_class, "_model_analyzer_external_patch", False):
        return

    original_init = tensor_class.__init__

    def patched_init(self: Any, t: Any) -> None:
        if isinstance(t, onnx_module.TensorProto):
            is_external = t.data_location == onnx_module.TensorProto.EXTERNAL
            has_embedded_data = (
                bool(t.raw_data)
                or bool(t.float_data)
                or bool(t.int32_data)
                or bool(t.int64_data)
                or bool(t.double_data)
                or bool(t.string_data)
            )
            if is_external and not has_embedded_data:
                self.name = t.name
                self.proto = t
                self.shape = list(tensor_module.shape_of_initializer(t))
                self.numpy = None
                self.type = tensor_module.STATIC_TENSOR
                self.dtype = tensor_module.onnxdtype2npdtype(t.data_type)
                self.sparsity_search()
                return
        original_init(self, t)

    tensor_class.__init__ = patched_init
    tensor_class._model_analyzer_external_patch = True


def analyze(
    model_path: str,
    tokens_per_step: int | None = None,
    dynamic_shapes: dict[str, tuple[int, ...]] | None = None,
):
    try:
        import onnx
        import onnx_tool
    except ImportError as exc:
        raise RuntimeError("需要安装 onnx-tool 依赖：pip install .[onnx]") from exc

    _patch_onnx_tool_for_missing_external_data(onnx, onnx_tool)
    model = onnx.load(Path(model_path), load_external_data=False)
    _apply_dynamic_shapes_to_model(model, dynamic_shapes)
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:
        pass

    wrapped = onnx_tool.Model(model, {"verbose": False})
    graph = wrapped.graph
    graph.graph_reorder_nodes()
    _normalize_graph_tensor_shapes(graph)
    graph.valid_shape = True
    graph.profile()

    graph_inputs = set(getattr(graph, "input", []))
    initializers = set(getattr(graph, "initials", []))
    input_shapes = [
        _normalize_onnx_tool_shape(graph.tensormap[name].get_shape())
        for name in graph_inputs
        if name not in initializers and name in graph.tensormap
    ]
    inferred_tokens = estimate_tokens_per_step(input_shapes, override=tokens_per_step)

    nodes: list[NodeStat] = []
    for key, node in graph.nodemap.items():
        input_shapes_for_node = [
            _normalize_onnx_tool_shape(graph.tensormap[name].get_shape())
            for name in node.input
            if name in graph.tensormap
        ]
        output_shapes_for_node = [
            _normalize_onnx_tool_shape(graph.tensormap[name].get_shape())
            for name in node.output
            if name in graph.tensormap
        ]
        macs = getattr(node, "macs", [0, 0])
        forward_macs = macs[0] if isinstance(macs, (list, tuple)) and macs else 0
        flops = int(round(float(forward_macs) * 2))
        params = int(round(float(getattr(node, "params", 0))))
        activation_elements = sum(shape_numel(shape, default=0) for shape in output_shapes_for_node)
        nodes.append(
            NodeStat(
                name=getattr(node, "name", "") or key,
                op_type=getattr(node, "op_type", "Unknown"),
                input_shapes=input_shapes_for_node,
                output_shapes=output_shapes_for_node,
                flops=flops,
                activation_elements=activation_elements,
                params=params,
                covered=True,
            )
        )

    return summarise_nodes(
        framework="onnx-tool",
        source=str(Path(model_path).resolve()),
        nodes=nodes,
        total_params=int(round(float(getattr(graph, "params", 0)))),
        input_shapes=input_shapes,
        tokens_per_step=inferred_tokens,
    )
