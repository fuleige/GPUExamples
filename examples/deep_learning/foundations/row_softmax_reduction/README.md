# Row-wise Softmax Reduction

这个示例演示神经网络中非常常见的一类“矩阵元素归并”任务：对矩阵的某个维度做 reduction，再把归约结果用于每个元素的后续计算。

本例实现二维 logits 矩阵的按行 softmax：

```text
probs[row, col] =
    exp(logits[row, col] - max(logits[row, :])) /
    sum(exp(logits[row, :] - max(logits[row, :])))
```

在神经网络里，`ROWS` 可以理解为 `batch_size * token_count`，`COLS` 可以理解为类别数、词表分片、注意力长度或隐藏维度。每一行都需要先归约出最大值，再归约出指数和，最后才能写回每个元素的概率。

## 这类任务常见吗

非常常见。CUDA 里通常称为 **reduction** 或 **segmented reduction**：

- **全局归约**：对整个张量求和、最大值、范数，例如 loss sum、梯度范数。
- **按行/按列归约**：对矩阵某个维度求 `sum`、`max`、`mean`、`variance`，例如 softmax、layer normalization、batch normalization、attention score normalization。
- **分组归约**：按 batch、head、channel 或 block 分组统计，例如分组归一化、embedding bag、稀疏特征聚合。

矩阵乘法主要是乘加累积；softmax、layer norm、loss、pooling、attention mask 处理等则大量依赖对元素集合的归并。

## 工程化怎么处理

真实工程通常不会为每个 reduction 都写一个独立的朴素 kernel，而会按场景选择：

- **优先使用库或框架内核**：cuDNN、CUB、Thrust、PyTorch/TensorFlow 内置 kernel、Triton kernel、FlashAttention 等，通常已经处理了数据布局、向量化、warp 级归约和多种尺寸。
- **融合 kernel**：把 `max -> exp -> sum -> normalize`、dropout、mask、scale 等操作融合，减少 global memory 读写和 kernel launch 开销。
- **按维度选择策略**：短行可以一个 warp 一行；中等长度可以一个 block 一行；很长的行可能需要多个 block 协作并做二级归约。
- **重视数值稳定性**：softmax 一般先减行最大值；variance 常用更稳定的公式或分阶段累积；混合精度下常用 FP32 做归约。
- **处理边界和布局**：真实张量可能有 padding、stride、mask、非连续布局和不同 dtype，工程实现需要明确这些约束。

本示例采用“一个 block 处理一行”的中等尺寸策略，重点展示核心机制，而不是替代生产级 softmax。

## 核心概念

- **Grid / block 划分**：`grid.x = ROWS`，每个 block 负责一行；`blockDim.x = 256`，block 内 thread 以 `col += blockDim.x` 的方式覆盖整行。
- **Shared memory**：block 内所有 thread 把自己的局部 `max` 或局部 `sum` 写入 shared memory，再做树形归约。
- **同步需求**：每一轮归约后使用 `__syncthreads()`，保证下一轮读取的是完整的上一轮结果。
- **边界处理**：`COLS` 不需要是 256 的倍数，stride 循环用 `col < COLS` 防止越界。
- **无原子操作**：每一行只由一个 block 处理，每个输出元素只由一个 thread 写入，因此不需要 atomic。
- **数值稳定性**：先求行最大值，再计算 `exp(logit - row_max)`，避免大 logits 让指数溢出。
- **资源管理**：device memory 和 CUDA event 使用 RAII 包装；任意 CUDA API 失败时，已创建资源仍会被释放。
- **结果验证**：CPU 端用 double 计算参考 softmax，并检查 GPU 输出和每行概率和是否接近 1。

## 构建

本项目约定显式使用 CUDA 编译器路径，不依赖 `PATH`：

```bash
/usr/local/cuda/bin/nvcc -std=c++17 -O2 -lineinfo row_softmax_reduction.cu -o row_softmax_reduction
```

也可以使用当前目录的 Makefile：

```bash
make
```

`Makefile` 中默认设置：

```make
NVCC ?= /usr/local/cuda/bin/nvcc
```

## 运行

默认运行 `512 x 1024` 的 logits 矩阵：

```bash
./row_softmax_reduction
```

也可以指定 `ROWS COLS`：

```bash
./row_softmax_reduction 128 1000
```

输出示例：

```text
Row-wise softmax reduction succeeded
Logits: 128 x 1000
Threads per row: 256
Blocks: 128
Shared memory per block: 1024 bytes
Kernel time: 0.123 ms
Max probability error: 1.49012e-08
Max row sum error: 1.19209e-07
```

## 文件

- `row_softmax_reduction.cu`：CUDA kernel、host 端内存管理、CPU 参考实现和结果校验。
- `Makefile`：独立构建和运行入口。
