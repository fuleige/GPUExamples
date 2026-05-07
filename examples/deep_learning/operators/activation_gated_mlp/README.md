# Activation / Gated MLP Forward

本目录规划现代 MLP block 中常见的 elementwise 和融合前向算子：

- `gelu_forward.cu`：GELU，包括精确版本和 tanh 近似说明。
- `silu_forward.cu`：SiLU / Swish。
- `bias_gelu_forward.cu`：bias + GELU 融合。
- `swiglu_forward.cu`：`out = silu(gate + gate_bias) * (up + up_bias)`。

## 学习重点

- elementwise kernel 的核心是连续读写、向量化访问和边界检查。
- bias 与 activation 融合可以减少一次 global memory 读写和一次 kernel launch。
- SwiGLU 体现现代 Transformer MLP 常见的门控结构，比单独展示过时的 sigmoid/tanh 更有学习价值。
- CPU 参考实现要使用相同近似公式，避免把公式差异误判为 CUDA 误差。

## 计划状态

- P0：实现 `swiglu_forward.cu`，同时覆盖 SiLU 和逐元素乘法。
- P0：实现 `bias_gelu_forward.cu`，讲清楚 tanh 近似的误差来源。
- P1：单独保留 `gelu_forward.cu` 和 `silu_forward.cu` 作为更小的入门示例。
