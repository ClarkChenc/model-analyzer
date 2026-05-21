# Registry 说明

## 目标

`registry/` 用来集中维护那些“会不断扩展，但不应该散落在业务代码里”的静态注册信息。

如果你是第一次进入 `docs/`，建议先看 [index.md](file:///Users/chencheng/project/model-analyzer/docs/index.md)。

当前 `registry/` 负责两类内容：

- 算子相关注册
- 硬件相关注册

这样做的目的有两个：

- 新增规则时尽量只改注册表，不改调用链路
- 让 `frontends/` 和 `core/` 读取统一来源，减少重复常量

## 目录结构

当前包含以下文件：

- [ops.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/ops.py)
- [hardware.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/hardware.py)
- [__init__.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/__init__.py)

## ops.py

[ops.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/ops.py) 维护的是“算子到 FLOPs 因子”的映射。

当前有两组注册：

- `ELEMENTWISE_FLOP_FACTORS`
- `ONNX_ELEMENTWISE_OP_FACTORS`

### ELEMENTWISE_FLOP_FACTORS

这是项目内部使用的通用命名注册表，主要给 `PyTorch frontend` 使用。

例如：

- `relu -> 1`
- `silu -> 4`
- `gelu -> 6`
- `softmax -> 5`
- `layer_norm -> 5`

在代码里主要通过 `get_elementwise_factor()` 读取。

当前使用位置可从这些入口追踪：

- [pytorch/analyzer.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/frontends/pytorch/analyzer.py)

### ONNX_ELEMENTWISE_OP_FACTORS

这是 ONNX 节点名到 FLOPs 因子的映射，主要给 `ONNX frontend` 使用。

例如：

- `Relu`
- `Gelu`
- `FastGelu`
- `Softmax`
- `LayerNormalization`
- `SkipLayerNormalization`
- `BiasGelu`
- `Add / Sub / Mul / Div`

当前使用位置：

- [onnx/analyzer.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/frontends/onnx/analyzer.py)

### 什么时候修改 ops.py

以下情况建议修改 [ops.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/ops.py)：

- 需要新增一个元素级算子的近似 FLOPs 因子
- ONNX 导出后出现新的融合节点，需要补因子映射
- 需要统一调整某类算子的统计口径

如果只是一个复杂算子需要完整公式，比如：

- `Attention`
- `Conv`
- `TransformerEncoderLayer`

这类逻辑仍应优先写在 [formulas.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/core/formulas.py)，而不是只放到注册表。

## hardware.py

[hardware.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/hardware.py) 维护的是“硬件型号到理论峰值”的映射。

当前核心对象：

- `GPU_PEAK_TFLOPS_REGISTRY`
- `get_hardware_registry()`

目前已经内置：

- `a100`
- `h100`
- `rtx4090`

每个设备下再按 dtype 区分，例如：

- `fp32`
- `tf32`
- `fp16`
- `bf16`

当前使用链路是：

- [registry/hardware.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/hardware.py)
- [core/hardware.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/core/hardware.py)
- [core/summary.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/core/summary.py)
- [analyzers/mfu.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/analyzers/mfu.py)

### 什么时候修改 hardware.py

以下情况建议修改 [hardware.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/hardware.py)：

- 新增 GPU 型号
- 为现有 GPU 增加新的 dtype 峰值
- 调整峰值口径，统一与文档或实验口径保持一致

## __init__.py

[__init__.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/__init__.py) 是统一导出入口。

它的作用是：

- 暴露常用注册表对象
- 降低外部模块直接依赖具体文件路径的必要性

如果后续 `registry/` 继续增长，建议优先通过这个文件对外暴露稳定 API。

## 推荐使用方式

### 新增元素级算子因子

1. 在 [ops.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/ops.py) 增加映射
2. 如果是 ONNX 节点，同时补 `ONNX_ELEMENTWISE_OP_FACTORS`
3. 运行相关测试和 CLI 验证

如果需要完整流程和最小实例，继续看 [add-operator.md](file:///Users/chencheng/project/model-analyzer/docs/guides/add-operator.md)。

### 新增 GPU 峰值

1. 在 [hardware.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/hardware.py) 增加型号与 dtype
2. 通过 `model-analyzer mfu --gpu <name>` 验证是否能正确读取

## 当前边界

当前 `registry/` 还不是一个“完整规则引擎”，而是一个轻量注册层。

它目前更适合存放：

- 简单因子表
- 名称映射
- 硬件峰值表

后续如果项目继续增长，可以把它扩成：

- 真正的算子规则注册器
- 硬件 profile 注册器
- 框架别名和 dtype 规范化注册器
