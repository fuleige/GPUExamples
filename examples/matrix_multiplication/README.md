# Matrix Multiplication

这个示例演示如何用 CUDA 计算矩阵乘法：

```text
C[M x N] = A[M x K] * B[K x N]
```

示例使用 `16 x 16` 的 thread block。每个 thread 负责计算输出矩阵 `C` 的一个元素，每个 block 计算一个 `16 x 16` 的输出 tile。kernel 会把 `A` 和 `B` 的当前 tile 加载到 shared memory，所有 thread 同步后再做乘加。源码中的详细中文注释与本 README 的学习点对应，便于从文档跳回代码理解每个设计决策。

## 核心概念

- **Grid / block 划分**：程序使用一维 CUDA grid，`blockIdx.x` 是线性输出 tile 编号；`tile_col = blockIdx.x % tile_cols`，`tile_row = blockIdx.x / tile_cols`。这种映射避免大行数矩阵触发二维 `grid.y` 限制；`blockDim` 固定为 `16 x 16`。
- **Shared memory**：每个 block 复用一小块 `A` 和 `B` 数据，减少同一 tile 内重复读取 global memory。
- **边界处理**：矩阵尺寸不需要是 16 的倍数；越界位置加载为 `0.0f`，最终写回前再次检查 `row < M && col < N`。
- **同步需求**：`__syncthreads()` 保证 tile 数据加载完成后再参与计算，也保证下一轮 tile 覆盖 shared memory 前本轮计算已经结束。
- **资源管理**：device memory 和 CUDA event 使用 RAII 包装；如果中途 CUDA API 报错，已经创建的资源会在栈展开时释放。
- **启动参数检查**：运行前会查询当前 GPU 的 `maxThreadsPerBlock`、`sharedMemPerBlock` 和一维 `maxGridSize[0]`，避免用非法 launch configuration 启动 kernel。
- **结果验证**：程序在 CPU 上计算参考结果，并用容差检查 GPU 输出。

这个实现用于学习 tiled matrix multiplication 的基本结构，不是通用高性能 GEMM。实际生产场景通常应优先使用 cuBLAS，或进一步考虑 tensor core、数据布局、occupancy、memory coalescing、bank conflict 和多级 tiling。

## 构建

本项目约定显式使用 CUDA 编译器路径，不依赖 `PATH`：

```bash
/usr/local/cuda/bin/nvcc -std=c++17 -O2 -lineinfo matrix_mul_tiled.cu -o matrix_mul_tiled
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

默认运行 `256 x 256` 矩阵乘法：

```bash
./matrix_mul_tiled
```

也可以指定 `M K N`：

```bash
./matrix_mul_tiled 128 256 64
```

输出示例：

```text
Matrix multiplication succeeded
A: 128 x 256
B: 256 x 64
C: 128 x 64
Tile size: 16 x 16
Output tiles: 8 x 4 (32 blocks)
Kernel time: 0.123 ms
Max absolute error: 0
```

## 文件

- `matrix_mul_tiled.cu`：CUDA kernel、host 端内存管理、CPU 参考实现和结果校验。
- `Makefile`：独立构建和运行入口。
