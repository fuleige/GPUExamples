# Foundations

本目录放置深度学习 CUDA 算子的前置基础示例。这些示例不是孤立的 CUDA 练习，而是为后续 Linear、Normalization、Attention、MLP 和 Vision 算子服务。

## 示例

- `matrix_multiplication/`：tiled matrix multiplication，对应 Linear、MLP 和 Attention 中的 GEMM 基础。
- `row_softmax_reduction/`：row-wise softmax reduction，对应 Attention softmax、LayerNorm、RMSNorm 等按行统计场景。

## 约定

- 示例保持单目录独立构建。
- `Makefile` 显式使用 `/usr/local/cuda/bin/nvcc`。
- README 与源码中文注释需要互相对应，帮助学习者从文档追踪到 CUDA 设计决策。
