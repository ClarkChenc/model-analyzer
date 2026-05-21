# 公式与统计口径

如果你是从扩展流程进入，建议配合 [add-operator.md](file:///Users/chencheng/project/model-analyzer/docs/guides/add-operator.md) 一起阅读。

## FLOPs 口径

当前默认采用常见 HPC 口径：

- 1 次乘法 + 1 次加法 = `2 FLOPs`

这意味着：

- `Linear` 和 `MatMul` 都按乘加双计
- 元素级算子按近似单操作或固定因子统计
- `Embedding` 默认视为查表，不计入 FLOPs

## 已实现公式

### Linear

```text
FLOPs = 2 * batch_tokens * in_features * out_features
```

其中 `batch_tokens` 对应除最后一维以外的元素乘积。

### MatMul

```text
FLOPs = 2 * output_elements * k
```

适用于常见矩阵乘和批矩阵乘。

### Conv

```text
FLOPs = 2 * output_elements * (in_channels / groups) * kernel_volume
```

### Elementwise

```text
FLOPs = factor * output_elements
```

当前近似因子：

- `ReLU`：`1`
- `SiLU`：`4`
- `GELU`：`6`
- `Softmax`：`5`
- `LayerNorm`：`5`

### MultiheadAttention

当前按近似分解计算：

- `QKV + output projection`
- `QK^T`
- `Softmax`
- `AV`

近似公式体现为：

```text
projections = 4 * 2 * tokens * embed_dim * embed_dim
attention_scores = 2 * batch * heads * seq * seq * head_dim
attention_mix = attention_scores
softmax = 5 * batch * heads * seq * seq
total = projections + attention_scores + attention_mix + softmax
```

这是一个适用于 MVP 的近似值，后续可以继续区分：

- causal mask
- grouped query attention
- flash attention
- kv cache decode

当前实现已经将 `Q/K/V projection`、`QK^T`、`Softmax`、`AV`、`output projection` 拆开累计，便于后续继续细化不同 attention 变体。

### TransformerEncoderLayer

当前组合公式近似为：

- `1 x self-attention`
- `2 x layer norm`
- `2 x residual add`
- `2 x feed-forward linear`
- `1 x activation`

其中 feed-forward 部分为：

```text
ff_linear_total = linear(hidden -> ff) + linear(ff -> hidden)
ff_activation_total = activation_factor * ff_output_elements
```

## 激活量

当前使用“节点输出元素数”近似激活量：

```text
activation_elements = sum(output_tensor_numel)
```

这是逻辑激活规模，不直接等于显存占用。若需要换算字节数，可进一步乘以 dtype 字节数。

## 参数量

参数量默认按：

- `PyTorch`：`model.parameters()` 汇总
- `ONNX`：`initializer` 汇总

## tokens_per_step 推断

如果用户未显式传入 `--tokens-per-step`，当前采用启发式：

- 第一输入 shape 为 `[B, T, ...]` 时，取 `B * T`
- 第一输入 shape 为 `[T]` 时，取 `T`
- 否则取第一个输入张量元素数

对复杂模型建议显式声明，避免误判。

## MFU 口径

当前定义：

```text
flops_per_token = total_flops / tokens_per_step
achieved_tflops = tokens_per_second * flops_per_token / 1e12
MFU = achieved_tflops / peak_tflops
```

## 已知偏差来源

以下情况会导致估算与真实运行存在偏差：

- 图 trace 不完整
- ONNX shape inference 失败
- 算子融合后难以对应原始 op
- embedding、dropout、mask 等算子口径选择不同
- bench 场景与真实服务场景不一致

因此当前工具更适合作为：

- 模型间相对比较
- 性能归因初筛
- agent 自动分析的基础组件

而不是精确替代硬件 profiler。
