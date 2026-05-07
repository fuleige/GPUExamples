# Embedding / Position Forward

本目录规划 token embedding 和位置编码相关前向算子：

- `embedding_lookup_forward.cu`：根据 token id 从 embedding table gather 出向量。
- `rope_forward.cu`：Rotary Position Embedding，对 head_dim 中的成对元素做旋转。

## 学习重点

- Embedding lookup 是 gather 型访问，读地址由 token id 决定，coalescing 比连续 elementwise 更难。
- `padding_idx` 的推理行为需要明确：输出固定 padding vector，但 forward 不更新权重。
- RoPE 通常作用在 Q/K 上，按位置和维度频率计算旋转。
- head_dim 必须能按成对维度处理，kernel 要验证偶数维度或明确处理约束。

## 计划状态

- P1：先实现 `rope_forward.cu`，因为它直接服务 attention 示例。
- P1：再实现 `embedding_lookup_forward.cu`，重点讲 gather 访问和 padding。
