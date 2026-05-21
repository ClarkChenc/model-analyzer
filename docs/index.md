# 文档总览

## 目标

`docs/` 目录用于沉淀项目的设计、口径和扩展流程。

为了避免文档越来越多后难以查找，当前按目录分组：

- `docs/index.md`：总入口
- `docs/design/`：设计与口径
- `docs/guides/`：维护与扩展流程

如果你不确定应该先看哪篇文档，建议从这页开始。

## 快速总览

- [架构设计](file:///Users/chencheng/project/model-analyzer/docs/design/architecture.md)
  - 适合快速理解项目当前分层、职责边界和代码目录
- [公式与统计口径](file:///Users/chencheng/project/model-analyzer/docs/design/formulas.md)
  - 适合理解 FLOPs、激活量、tokens/s 和 MFU 的计算口径

## 核心设计

- [Transformer 支持说明](file:///Users/chencheng/project/model-analyzer/docs/design/transformer.md)
  - 适合理解当前 Transformer/LLM 路径的支持范围和已知限制
- [Registry 说明](file:///Users/chencheng/project/model-analyzer/docs/guides/registry.md)
  - 适合理解 `registry/` 的职责、硬件表和算子因子表的维护方式

## 扩展维护

- [新增算子流程](file:///Users/chencheng/project/model-analyzer/docs/guides/add-operator.md)
  - 适合在项目里新增一个算子规则时按步骤执行

## 推荐阅读路径

### 第一次了解项目

建议按这个顺序阅读：

1. [架构设计](file:///Users/chencheng/project/model-analyzer/docs/design/architecture.md)
2. [公式与统计口径](file:///Users/chencheng/project/model-analyzer/docs/design/formulas.md)
3. [Registry 说明](file:///Users/chencheng/project/model-analyzer/docs/guides/registry.md)

### 需要新增功能

建议按这个顺序阅读：

1. [架构设计](file:///Users/chencheng/project/model-analyzer/docs/design/architecture.md)
2. [Registry 说明](file:///Users/chencheng/project/model-analyzer/docs/guides/registry.md)
3. [新增算子流程](file:///Users/chencheng/project/model-analyzer/docs/guides/add-operator.md)
4. [公式与统计口径](file:///Users/chencheng/project/model-analyzer/docs/design/formulas.md)

### 需要理解 Transformer 路径

建议按这个顺序阅读：

1. [Transformer 支持说明](file:///Users/chencheng/project/model-analyzer/docs/design/transformer.md)
2. [公式与统计口径](file:///Users/chencheng/project/model-analyzer/docs/design/formulas.md)

## 文档维护约定

- 新增文档时，优先更新本页，把它挂到合适类别下
- 如果某篇文档面向扩展或维护流程，建议补“适合什么时候看”
- 如果某篇文档会频繁变动，尽量只保留稳定结论，把实现细节指向源码
