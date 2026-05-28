# Model Analyzer

`Model Analyzer` 是一个面向模型计算分析的 CLI 工具，目标是对不同来源的模型统一输出以下指标：

- `FLOPs`
- `参数量`
- `激活量`
- `tokens/s`
- `MFU`

当前 MVP 已支持：

- `PyTorch`：通过入口 Python 文件加载 `nn.Module` 与样例输入
- `ONNX`：通过图和 shape 推断恢复算子级统计

## 环境要求

运行本项目之前，建议先确认以下基础环境：

- `Python >= 3.10`
- `pip >= 23`
- 建议使用独立虚拟环境，如 `venv` 或 `conda`

按功能不同，还需要满足以下依赖前提：

- 基础 CLI：
  - 只需要 Python 环境，可直接安装基础包
- PyTorch 分析：
  - 需要安装 `PyTorch >= 2.2`
  - 当前静态分析依赖 `torch.fx`
- ONNX 分析与运行时能力：
  - 需要安装 `onnx >= 1.16`
  - 需要安装 `onnxruntime >= 1.18`
  - 需要安装 `numpy >= 1.26`
  - 如果使用 `onnx-tool` 分析入口，还需要安装 `onnx-tool >= 1.0.1`

如果你要计算 `MFU`，还需要准备以下信息之一：

- 通过 `--gpu` 指定内置 GPU 型号
- 通过 `--peak-tflops` 显式提供硬件理论峰值

如果你要在 `CUDA` 设备上运行 `PyTorch benchmark`，还需要确保：

- 本机 PyTorch 安装与 CUDA 环境匹配
- `torch.cuda.is_available()` 为 `True`

## 安装

仅安装基础包：

```bash
pip install -e .
```

安装 PyTorch 分析能力：

```bash
pip install -e ".[pytorch]"
```

安装 ONNX 分析与运行时能力：

```bash
pip install -e ".[onnx]"
```

安装开发依赖：

```bash
pip install -e ".[dev]"
```

## 命令概览

静态分析：

```bash
model-analyzer flops --framework pytorch --entry examples/torch_mlp.py
model-analyzer flops --framework pytorch --entry examples/torch_transformer.py
model-analyzer flops --framework onnx --model path/to/model.onnx
model-analyzer onnx-tool-flops --model path/to/model.onnx
```

运行时基准：

```bash
model-analyzer bench --framework pytorch --entry examples/torch_mlp.py --device cpu
model-analyzer bench --framework onnx --model path/to/model.onnx
```

计算 MFU：

```bash
model-analyzer mfu --framework pytorch --entry examples/torch_mlp.py --device cuda --dtype bf16 --gpu h100
model-analyzer mfu --framework onnx --model path/to/model.onnx --dtype fp16 --peak-tflops 312
```

输出 JSON：

```bash
model-analyzer flops --framework pytorch --entry examples/torch_mlp.py --json
model-analyzer onnx-tool-flops --model examples/tmp/wangzhibo_model.onnx --json
```

## onnx-tool FLOPs 分析

如果你想基于 `onnx-tool` 获取 ONNX 图的 FLOPs，可以使用独立命令：

```bash
model-analyzer onnx-tool-flops --model examples/tmp/wangzhibo_model.onnx
```

对于带动态 shape 的模型，可以显式指定输入 shape：

```bash
model-analyzer onnx-tool-flops \
  --model path/to/model.onnx \
  --input-shape input_ids=1,128 \
  --input-shape attention_mask=1,128
```

说明：

- 这个入口会优先显示 `GFLOPs`，括号中保留精确 `FLOPs`
- 默认会把未知或动态维度回填为 `1`，避免 `onnx-tool` 无法完成 shape infer
- 对带 external data 的 ONNX，会以 `load_external_data=False` 读取图结构，适合先做静态图级复杂度分析

## PyTorch 入口约定

为了适配“任意模型”，MVP 采用入口文件协议。入口文件需要至少提供：

- `build_model()`
- `sample_inputs()`

可选提供：

- `token_count(sample_inputs)`：显式声明每步 token 数，避免 CLI 自动推断误差

示例见 [torch\_mlp.py](file:///Users/chencheng/project/model-analyzer/examples/torch_mlp.py)。
Transformer 示例见 [torch\_transformer.py](file:///Users/chencheng/project/model-analyzer/examples/torch_transformer.py)。

## 当前支持的 FLOPs 规则

已覆盖的核心算子包括：

- `Linear`
- `MatMul`
- `Conv1d/2d/3d`
- `Embedding`
- `LayerNorm`
- `MultiheadAttention`
- `TransformerEncoderLayer`
- `Softmax`
- `GELU / SiLU / ReLU`
- 常见 ONNX `Add / Sub / Mul / Div`
- 常见 ONNX `SkipLayerNormalization / BiasGelu / Attention`

不支持的算子会：

- 标记为 `unknown`
- 保留节点信息
- 在报告中显示覆盖率

## MFU 定义

默认采用：

```text
achieved_model_flops = tokens_per_second * flops_per_token
MFU = achieved_model_flops / peak_hardware_flops
```

其中 `peak_hardware_flops` 有两种来源：

- 通过 `--peak-tflops` 显式传入
- 通过 `--gpu` 使用内置映射表

当前内置 GPU 映射包括：

- `a100`
- `h100`
- `rtx4090`

## 文档

- [文档总览](file:///Users/chencheng/project/model-analyzer/docs/index.md)
- [架构设计](file:///Users/chencheng/project/model-analyzer/docs/design/architecture.md)
- [公式与统计口径](file:///Users/chencheng/project/model-analyzer/docs/design/formulas.md)
- [Registry 说明](file:///Users/chencheng/project/model-analyzer/docs/guides/registry.md)
- [新增算子流程](file:///Users/chencheng/project/model-analyzer/docs/guides/add-operator.md)
- [Transformer 支持说明](file:///Users/chencheng/project/model-analyzer/docs/design/transformer.md)

## 项目结构

当前代码按职责拆分为：

- `src/model_analyzer/frontends/`：按框架拆分输入适配逻辑
- `src/model_analyzer/analyzers/`：按分析任务拆分调度逻辑
- `src/model_analyzer/tools/`：放独立工具实现，如基于 `onnx-tool` 的专用分析入口
- `src/model_analyzer/reporters/`：按输出格式拆分渲染逻辑
- `src/model_analyzer/core/`：共享数据结构、公式、硬件解析与汇总逻辑
- `src/model_analyzer/registry/`：集中管理算子规则和硬件注册表

`registry/` 的详细用法见 [registry.md](file:///Users/chencheng/project/model-analyzer/docs/guides/registry.md)。<mccoremem id="03g5sl71lmaq2r4kvzbci485p" />

## 当前限制

- `PyTorch` 依赖 `torch.fx`，某些动态控制流模型无法完整 trace
- `ONNX` bench 当前走 `CPUExecutionProvider`
- `tokens_per_step` 默认使用启发式推断，复杂多输入模型建议显式提供
- 训练态 FLOPs 目前未单独建模，当前以单次前向为主

## 后续规划

- 增加训练态 `forward/backward` FLOPs 估算
- 增加更完整的 Transformer/LLM 规则，如 decoder-only block、KV cache 和 fused attention
- 支持更多硬件峰值库和自动设备探测
- 输出更适合 agent 集成的结构化结果
- 封装为可直接接入 agent 的 skill
