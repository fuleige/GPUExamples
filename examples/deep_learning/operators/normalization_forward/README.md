# Normalization Forward

本目录规划现代模型推理中常见的归一化前向算子：

- `rms_norm_forward.cu`：Root Mean Square LayerNorm，常见于 LLM block。
- `layer_norm_forward.cu`：LayerNorm，常见于 Transformer、ViT 和通用序列模型。

## 学习重点

- 每个 row 通常对应一个 token 或一个样本的 hidden vector。
- RMSNorm 需要对平方和做 row reduction；LayerNorm 需要对均值和方差做 row reduction。
- 归约统计值使用 FP32 累积，再把 scale/bias 应用到每个元素。
- `hidden_size` 不要求是 block 大小的倍数，kernel 用 stride loop 处理尾部。
- LayerNorm 和 RMSNorm 在推理时仍基于当前输入统计，不依赖 BatchNorm 那种 running mean/variance。

## 计划状态

- P0：先实现 `rms_norm_forward.cu`，复用 row reduction 学习路径。
- P0：再实现 `layer_norm_forward.cu`，对比 mean/variance 与 RMS 的差异。
- P1：按需要补充 group norm，但不作为首批重点。
