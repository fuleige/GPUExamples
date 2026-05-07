# Attention Forward

本目录规划注意力前向算子。首批聚焦 scaled dot-product attention：

```text
scores = Q * K^T * scale + mask
prob   = softmax(scores)
out    = prob * V
```

## 学习重点

- `Q`、`K`、`V` 通常按 `[batch, heads, seq, head_dim]` 或等价连续布局组织。
- causal mask 会把未来 token 的 score 置为负无穷，softmax 前必须处理。
- softmax 需要先减 row max 保证数值稳定。
- GQA/MQA 的关键是 query head 数量大于 key/value head 数量时的 head 映射。
- 教学版先保持清晰的数据流；后续再解释为什么生产实现会使用 FlashAttention 或 memory-efficient attention 减少显存读写。

## 计划状态

- P0：实现 `scaled_dot_product_attention_forward.cu`，支持 causal mask 和 `dropout_p = 0`。
- P1：补充 GQA head 映射示例。
- P1：补充分块 attention 的学习版说明，但不把它包装成生产级 FlashAttention。
