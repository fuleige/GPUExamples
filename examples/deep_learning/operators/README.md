# Deep Learning Operators

这个目录用于集中规划和实现现代深度学习中常见的 CUDA 前向算子。目标不是复刻完整框架，也不是替代 cuBLAS、cuDNN、Triton 或 FlashAttention，而是把关键算子的 CUDA 线程划分、内存访问、归约、融合和数值稳定性讲清楚。

本专区只实现 **forward**。反向传播、优化器、训练状态更新和分布式通信不进入首批范围。

## 选择标准

算子进入本目录需要满足至少一个条件：

- 今天的 Transformer、LLM、多模态、扩散模型或现代 CNN/ViT 推理路径中仍然常见。
- 能展示 CUDA 编程里有代表性的模式，例如 tiled GEMM、row reduction、warp/block 归约、coalesced load、shared memory 复用、mask 处理、layout 转换或 kernel fusion。
- 可以独立构建、独立运行，并能用 CPU 参考实现验证结果。

首批不优先实现的内容：

- RNN、LSTM、GRU、Local Response Norm 这类不再是现代主流模型推理路径核心的模块。
- 训练专用 dropout。forward-only 推理路径中 dropout 通常关闭，放在注意力示例里也只保留 `dropout_p = 0` 的验证约束。
- 大而全的 cuDNN/cuBLAS 替代实现。示例会说明真实工程应优先使用成熟库。

## 目录规划

| 目录 | 首批算子 | 主要学习点 | 优先级 |
| --- | --- | --- | --- |
| `linear_tensor_core_gemm/` | Linear forward、bias add、FP16/FP32 accumulation 的 WMMA/Tensor Core 版本 | tiled GEMM、矩阵布局、边界补零、Tensor Core tile、FP32 累积 | P0 |
| `normalization_forward/` | LayerNorm、RMSNorm | 按 token/row 归约、均值/方差或 RMS、FP32 统计、affine 参数读取 | P0 |
| `activation_gated_mlp/` | GELU、SiLU、bias + activation、SwiGLU forward | elementwise kernel、向量化读写、激活函数近似、MLP 中的融合机会 | P0 |
| `attention_forward/` | scaled dot-product attention、causal mask、GQA 形状约束 | QK^T、scale、mask、softmax、PV、分块注意力和数值稳定性 | P0 |
| `embedding_position/` | Embedding lookup、RoPE | gather 访问、padding id、位置编码、半精度向量处理 | P1 |
| `vision_convolution/` | Conv2d forward、depthwise Conv2d、简单 pooling | NHWC/NCHW 布局、channel/group 映射、卷积边界、共享内存复用 | P1 |

已有的 `examples/deep_learning/foundations/matrix_multiplication/` 和 `examples/deep_learning/foundations/row_softmax_reduction/` 是本目录的基础前置示例：前者对应 Linear/GEMM，后者对应 softmax、LayerNorm 和 attention 中大量出现的 row reduction。

## 实现顺序

1. `normalization_forward/rms_norm_forward.cu`
   - 一行对应一个 token 的 hidden vector。
   - 每个 block 处理一行，用 shared memory 做平方和归约。
   - CPU 参考实现使用 double 累积，验证最大误差。

2. `normalization_forward/layer_norm_forward.cu`
   - 在 RMSNorm 基础上增加均值和方差两次归约。
   - 重点解释为什么训练和推理都使用当前输入统计，而不是 moving average。

3. `activation_gated_mlp/swiglu_forward.cu`
   - 实现 `out = silu(gate + gate_bias) * (up + up_bias)`。
   - 展示 bias、activation 和 multiply 融合成一个 kernel，减少 global memory 往返。

4. `attention_forward/scaled_dot_product_attention_forward.cu`
   - 先实现教学版：每个 batch/head/query row 使用清晰的两阶段计算和 softmax。
   - 支持 causal mask，不做 dropout。
   - 文档明确它不是 FlashAttention，只用于理解 attention forward 的数据流。

5. `linear_tensor_core_gemm/linear_tensor_core_wmma.cu`
   - 在已有 tiled GEMM 概念上补充 WMMA/Tensor Core。
   - 使用 FP16 输入和 FP32 累积，处理非 tile 倍数时的边界补零。

6. `embedding_position/rope_forward.cu`
   - 对 `[batch, seq, heads, head_dim]` 或扁平等价布局应用 RoPE。
   - 重点解释相邻维度成对旋转、位置索引和内存连续性。

7. `vision_convolution/conv2d_nhwc_forward.cu`
   - 先做直接卷积教学版，再考虑 depthwise/group 版本。
   - 说明真实工程中 cuDNN 或框架 kernel 的优先级。

## 每个示例的验收标准

- 目录内包含 `README.md`、`.cu` 源文件和独立 `Makefile`。
- `Makefile` 默认使用 `NVCC ?= /usr/local/cuda/bin/nvcc`，不依赖 `PATH` 中存在 `nvcc`。
- host 端包含输入校验、CUDA API 错误检查、kernel launch 错误检查和同步后错误检查。
- device memory、event、stream 等资源必须有明确生命周期，优先使用 RAII 包装。
- kernel 必须处理非整除尺寸、padding、mask 或 layout 边界，不能隐式要求输入恰好是 block/tile 倍数。
- CPU 参考实现保持简单确定，输出最大误差、关键 launch 配置和 kernel 时间。
- README 解释示例目标、线程/块划分、内存访问方式、同步需求、数值稳定性、构建命令和运行方式。

## 参考范围

规划按现代 PyTorch API 中仍然常见的 building blocks 对齐：`Linear`、`Conv2d`、`LayerNorm`、`RMSNorm`、`GELU`、`SiLU`、`Embedding`、`MultiheadAttention` 和 `scaled_dot_product_attention`。注意力部分优先学习 `scaled_dot_product_attention` 的数据流，因为它也是现代框架选择 FlashAttention、memory-efficient attention 或 C++ math kernel 的公共接口抽象。
