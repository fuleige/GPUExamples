# Linear / Tensor Core GEMM Forward

本目录规划线性层相关前向算子：

- `linear_bias_forward.cu`：教学版 `Y = X * W^T + b`，用 FP32 tiled GEMM 展示 Linear 的基本数据流。
- `linear_tensor_core_wmma.cu`：FP16 输入、FP32 累积的 WMMA/Tensor Core 版本。

## 学习重点

- Linear forward 本质上是把任意前导维度展平成 `M`，再做 `[M, K] x [N, K]^T -> [M, N]`。
- bias 可以在写回 `Y` 时融合，避免额外 elementwise kernel。
- Tensor Core 示例要解释 warp 级 tile、矩阵布局、K 维循环、非 tile 倍数补零和 FP32 累积误差。
- 真实工程应优先使用 cuBLAS/cuBLASLt；本目录只做可读、可验证的学习实现。

## 计划状态

- P0：先实现 FP32 `linear_bias_forward.cu`。
- P0：再实现 WMMA 版本，明确 GPU 架构和 dtype 约束。
- P1：补充 batched linear 形状说明，但仍保持单文件独立运行。
