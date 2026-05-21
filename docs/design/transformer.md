# Transformer 支持说明

## 当前覆盖范围

当前版本对 Transformer/LLM 路径提供两种支持方式：

- 显式模块路径：`Embedding + LayerNorm + MultiheadAttention + MLP + Residual`
- 组合模块路径：`nn.TransformerEncoderLayer`

这意味着：

- 如果模型由显式子模块组成，报告里会看到更细粒度的节点统计
- 如果模型封装成 `TransformerEncoderLayer`，工具会直接使用组合公式给出整体 FLOPs

## 推荐入口写法

如果你希望报告尽量细粒度，推荐像 [torch_transformer.py](file:///Users/chencheng/project/model-analyzer/examples/torch_transformer.py) 这样显式写出：

- `LayerNorm`
- `MultiheadAttention`
- `ResidualAdd`
- `FeedForward`

这样在报告中更容易定位：

- attention 是否主导计算
- MLP 是否比 attention 更重
- 残差与归一化的占比

## Attention 口径

当前 `MultiheadAttention` 的 FLOPs 由以下部分组成：

- `Q projection`
- `K projection`
- `V projection`
- `QK^T`
- `Softmax`
- `AV`
- `Output projection`

默认公式假设：

- 乘加双计，即 `1 MAC = 2 FLOPs`
- self-attention 下 `query_length = kv_length`
- 输出投影默认计入

## Encoder Layer 口径

`TransformerEncoderLayer` 当前按以下逻辑近似：

- 1 个 self-attention
- 2 个 layer norm
- 2 个 residual add
- 2 个 feed-forward linear
- 1 个 activation

如果 activation 为 `gelu`，会采用更高的元素级近似因子；否则默认按 `relu` 口径近似。

## ONNX 注意事项

ONNX 导出后，Transformer 相关结构可能会变成：

- 原始 `MatMul / Add / Softmax / LayerNormalization`
- 融合后的 `Attention`
- 融合后的 `SkipLayerNormalization`
- 融合后的 `BiasGelu`

当前工具已经对这些常见节点补了基础规则，但不同导出链路的图结构仍可能有差异。

## 已知限制

- decoder-only LLM 的 `KV cache decode` 口径尚未单独建模
- `FlashAttention` 等 fused kernel 暂未单独识别
- cross-attention 当前仍主要按 self-attention 场景近似
- `TransformerDecoderLayer` 还没有单独的组合公式

## 下一步建议

如果后续要继续增强 LLM 支持，建议优先补：

- decoder block 组合公式
- prefill 与 decode 的分离统计
- KV cache 相关激活与带宽估算
- fused attention 算子识别
