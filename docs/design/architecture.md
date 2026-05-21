# 架构设计

如果你想先了解所有文档的组织方式，建议先看 [index.md](file:///Users/chencheng/project/model-analyzer/docs/index.md)。

## 目标

`Model Analyzer` 需要统一处理不同来源的模型，并以一致的方式输出静态复杂度和运行时效率指标。

当前架构拆为四层：

- `frontend`
- `core`
- `reporter`
- `cli`

## Frontend

### PyTorch

`PyTorch frontend` 负责：

- 加载用户入口文件
- 调用 `build_model()` 构建模型
- 调用 `sample_inputs()` 构建样例输入
- 使用 `torch.fx` + `ShapeProp` 提取图和张量 shape
- 将图节点转成统一 `NodeStat`

这一层主要解决“模型如何进入分析器”的问题。

### ONNX

`ONNX frontend` 负责：

- 加载 ONNX 模型
- 尝试执行 shape inference
- 解析 `graph.input / value_info / output / initializer`
- 将 ONNX 节点转成统一 `NodeStat`

这一层主要解决“导出图如何转成统一分析对象”的问题。

## Core

`core.py` 提供：

- 公共数据结构
- FLOPs 公式
- token 推断
- GPU 峰值映射
- MFU 计算逻辑

核心对象包括：

- `NodeStat`
- `AnalysisSummary`
- `RuntimeResult`
- `MFUResult`

## Reporter

`reporters.py` 负责把结构化数据渲染为：

- 终端文本
- JSON

后续如果要接入 agent skill，这层可以继续增加：

- 机器可读 schema
- markdown 报告
- HTML 报告

## CLI

当前提供三个命令：

- `flops`
- `bench`
- `mfu`

命令职责分别是：

- `flops`：只看静态复杂度
- `bench`：只测吞吐和延迟
- `mfu`：将静态与动态数据合并

## 扩展点

后续最重要的扩展点有三个：

- 新框架 frontend
- 新算子 FLOPs 规则
- 更完整的 runtime backend

例如：

- 新增 `TensorRT` frontend
- 给 `FlashAttention` 注册更准确的规则
- 为 `ONNX Runtime` 增加 GPU provider

## 目录约定

当前代码目录已经细化为：

- `src/model_analyzer/core/models.py`
- `src/model_analyzer/core/formulas.py`
- `src/model_analyzer/core/hardware.py`
- `src/model_analyzer/core/summary.py`
- `src/model_analyzer/core/utils.py`
- `src/model_analyzer/frontends/common.py`
- `src/model_analyzer/frontends/pytorch/`
- `src/model_analyzer/frontends/onnx/`
- `src/model_analyzer/analyzers/flops.py`
- `src/model_analyzer/analyzers/runtime.py`
- `src/model_analyzer/analyzers/mfu.py`
- `src/model_analyzer/reporters/text.py`
- `src/model_analyzer/reporters/json_output.py`
- `src/model_analyzer/cli.py`

当前分层约定：

- `frontends/`：负责加载不同模型来源并提取统一分析输入
- `analyzers/`：负责调度静态分析、运行时分析和 MFU 组合分析
- `reporters/`：负责输出终端文本和 JSON
- `core/`：负责共享数据结构、公式、硬件解析和汇总逻辑
- `registry/`：负责集中维护算子因子表和硬件峰值注册表，详细说明见 [registry.md](file:///Users/chencheng/project/model-analyzer/docs/guides/registry.md)

后续如果项目继续增长，建议再补充：

- `registry/ops.py`
- `registry/hardware.py`
