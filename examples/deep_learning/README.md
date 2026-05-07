# Deep Learning Examples

这个目录是项目的主要学习入口，所有示例都围绕深度学习中的前向计算组织。

## 子目录

- `foundations/`：深度学习算子会反复用到的 CUDA 基础模式，例如 tiled GEMM 和 row-wise reduction。
- `operators/`：现代模型中的常见前向模块规划和实现，例如 normalization、MLP activation、attention、embedding、RoPE 和 convolution。

## 推荐顺序

1. 先看 `foundations/matrix_multiplication/`，理解矩阵乘法和 shared memory tile。
2. 再看 `foundations/row_softmax_reduction/`，理解按行归约和 softmax 数值稳定性。
3. 然后进入 `operators/`，按 P0 优先级实现或学习具体深度学习模块。

每个完整示例都应能独立 `make`、独立运行，并用 CPU 参考结果验证 GPU 输出。
