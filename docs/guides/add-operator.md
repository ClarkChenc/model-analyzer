# 新增算子流程

## 适用场景

当你需要让项目支持一个新的算子统计时，优先使用这份流程。

典型场景：

- PyTorch 图里出现了未覆盖算子
- ONNX 导出后出现了新的融合节点
- 现有算子的统计口径需要调整

## 总体流程

新增一个算子通常分为 4 步：

1. 确认算子类型和归属路径
2. 在 `core/` 或 `registry/` 增加规则
3. 在对应 `frontend` 接线
4. 增加测试并执行 CLI 验证

## 步骤 1：确认算子归属

先判断是“复杂公式”还是“元素级因子”：

- 复杂公式：
  - 例如 `Attention`、`Conv`、`TransformerEncoderLayer`
  - 放在 [formulas.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/core/formulas.py)
- 元素级因子：
  - 例如 `Swish`、`HardSigmoid` 这类可用常数近似的算子
  - 放在 [ops.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/ops.py)

## 步骤 2：新增规则

### 路径 A：新增元素级算子

在 [ops.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/ops.py)：

1. 给 `ELEMENTWISE_FLOP_FACTORS` 增加内部名字
2. 如果是 ONNX 节点，给 `ONNX_ELEMENTWISE_OP_FACTORS` 增加映射

### 路径 B：新增复杂公式

在 [formulas.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/core/formulas.py)：

1. 新增函数
2. 在 [core/__init__.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/core/__init__.py) 导出

## 步骤 3：frontend 接线

根据来源修改对应文件：

- PyTorch：
  - [pytorch/analyzer.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/frontends/pytorch/analyzer.py)
- ONNX：
  - [onnx/analyzer.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/frontends/onnx/analyzer.py)

目标是把节点类型映射到：

- 新公式函数
- 或注册表因子

并返回 `NodeStat` 的 `flops`。

## 步骤 4：验证

至少做两层验证：

1. 单元测试
2. CLI 实跑

建议命令：

```bash
pytest -q
python -m model_analyzer flops --framework pytorch --entry examples/torch_transformer.py
```

如果是 ONNX 节点，额外准备一个最小 ONNX 样例再验证。

## 最小实例：新增 ONNX `HardSigmoid`

下面给一个最小例子，展示“新增元素级算子”该怎么改。

### 1) 修改注册表

文件：[ops.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/registry/ops.py)

```python
ELEMENTWISE_FLOP_FACTORS: dict[str, int] = {
    # ...
    "hard_sigmoid": 3,
}

ONNX_ELEMENTWISE_OP_FACTORS: dict[str, int] = {
    # ...
    "HardSigmoid": ELEMENTWISE_FLOP_FACTORS["hard_sigmoid"],
}
```

### 2) frontend 自动生效

当前 ONNX frontend 已经按 `ONNX_ELEMENTWISE_OP_FACTORS` 统一读取：

- [onnx/analyzer.py](file:///Users/chencheng/project/model-analyzer/src/model_analyzer/frontends/onnx/analyzer.py)

所以通常不需要再改 ONNX 分支逻辑。

### 3) 补测试

推荐两种方式二选一：

- 方式 A：构造一个最小 ONNX 模型并断言 `HardSigmoid` 节点 FLOPs
- 方式 B：在已有 ONNX 样例中插入该节点并比较总 FLOPs 变化

## 文档同步要求

新增算子后，建议至少同步两处文档：

- [formulas.md](file:///Users/chencheng/project/model-analyzer/docs/design/formulas.md)：补统计口径或因子说明
- [registry.md](file:///Users/chencheng/project/model-analyzer/docs/guides/registry.md)：补注册项维护说明

如果新增的是较大功能模块，也请在 [index.md](file:///Users/chencheng/project/model-analyzer/docs/index.md) 补导航入口。
