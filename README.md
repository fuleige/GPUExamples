# GPUExamples

`GPUExamples` 是一个面向深度学习 CUDA 编程的学习项目。项目重点不是收集零散 CUDA 语法示例，而是围绕现代深度学习模型中的常见前向算子，展示它们在 GPU 上的线程划分、内存访问、归约、同步、数值稳定性和结果验证方式。

示例代码会尽量保持独立、可编译、可运行、可校验。实现目标是教学清晰，同时保留接近工程实践的错误检查、资源管理和边界处理。

## 目录结构

```text
examples/
└── deep_learning/
    ├── foundations/
    │   ├── matrix_multiplication/
    │   └── row_softmax_reduction/
    └── operators/
        ├── README.md
        ├── activation_gated_mlp/
        ├── attention_forward/
        ├── embedding_position/
        ├── linear_tensor_core_gemm/
        ├── normalization_forward/
        └── vision_convolution/
```

## 学习路径

1. `examples/deep_learning/foundations/matrix_multiplication/`
   - 学习 tiled GEMM、shared memory、block/tile 划分和边界补零。
   - 这是 Linear、MLP、Attention 中矩阵乘法部分的前置基础。

2. `examples/deep_learning/foundations/row_softmax_reduction/`
   - 学习 row-wise reduction、shared memory 归约、softmax 数值稳定性。
   - 这是 LayerNorm、RMSNorm 和 Attention softmax 的前置基础。

3. `examples/deep_learning/operators/`
   - 规划现代深度学习常见前向算子，例如 Linear、LayerNorm、RMSNorm、GELU、SiLU、SwiGLU、scaled dot-product attention、RoPE、Embedding lookup、Conv2d。
   - 首批只实现 forward，不做训练反向传播、优化器或分布式通信。

## 构建要求

- Linux 环境。
- NVIDIA GPU 和可用 CUDA driver。
- CUDA Toolkit，项目默认编译器为 `/usr/local/cuda/bin/nvcc`。
- 支持 C++17 的 CUDA 编译链。

本项目不默认依赖 `PATH` 中存在 `nvcc`。每个示例目录的 `Makefile` 都应使用：

```make
NVCC ?= /usr/local/cuda/bin/nvcc
```

## 构建和运行

每个示例都可以在自己的目录中独立构建。例如：

```bash
cd examples/deep_learning/foundations/matrix_multiplication
make
./matrix_mul_tiled 128 256 64
```

另一个示例：

```bash
cd examples/deep_learning/foundations/row_softmax_reduction
make
./row_softmax_reduction 128 1000
```

也可以直接使用显式 `nvcc` 命令，具体命令以各示例目录内的 `README.md` 为准。

## 示例质量约定

- 每个完整示例目录包含 `README.md`、`.cu` 源文件和独立 `Makefile`。
- README 说明示例目标、核心 CUDA 概念、线程/块划分、内存访问、同步需求、构建命令、运行方式和输出验证。
- CUDA 代码包含输入校验、CUDA API 返回值检查、kernel launch 错误检查和同步后错误检查。
- device memory、host memory、stream、event 等资源必须有明确生命周期，优先使用 RAII 管理。
- kernel 必须处理非整除尺寸、padding、mask 或 layout 边界，不能隐式依赖特定输入尺寸。
- 如果有 CPU 参考实现，验证逻辑应简单、确定、可复现。
- 中文注释应解释关键 CUDA 设计决策，重点说明为什么这样划分线程/块、为什么需要 shared memory/同步/归约/融合，以及边界条件如何处理。

## 当前路线图

- P0：补齐 normalization forward：RMSNorm、LayerNorm。
- P0：补齐 activation/gated MLP forward：bias + GELU、SwiGLU。
- P0：补齐 attention forward：scaled dot-product attention、causal mask、`dropout_p = 0`。
- P0：补齐 Linear/Tensor Core GEMM forward：FP16 输入、FP32 累积的 WMMA 示例。
- P1：补齐 RoPE、Embedding lookup。
- P1：补齐 Conv2d NHWC、depthwise Conv2d 和简单 pooling。

真实生产场景中，GEMM、卷积和注意力通常应优先使用 cuBLAS/cuBLASLt、cuDNN、FlashAttention、Triton 或框架内置 kernel。本项目的实现用于学习核心机制和验证 CUDA 编程概念。
