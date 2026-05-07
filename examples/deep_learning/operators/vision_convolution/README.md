# Vision Convolution Forward

本目录规划现代视觉模型和扩散模型中仍然常见的卷积前向算子：

- `conv2d_nhwc_forward.cu`：直接卷积教学版。
- `depthwise_conv2d_forward.cu`：depthwise/group convolution。
- `avgpool2d_forward.cu`：简单 pooling，用于补充窗口访问和边界处理。

## 学习重点

- Conv2d forward 需要讲清楚 batch、channel、height、width 和 filter 维度的映射关系。
- NHWC 布局更容易展示 channel 连续访问；README 需要对比 NCHW 的常见框架布局。
- depthwise convolution 通过 `groups = in_channels` 限制每个输入 channel 只和自己的 filter 交互。
- padding、stride、dilation 都会影响输入索引计算，示例要显式校验参数。
- 真实工程应优先使用 cuDNN；本目录保留直接实现用于理解卷积数据流。

## 计划状态

- P1：实现 `conv2d_nhwc_forward.cu`，先覆盖 stride/padding，不急于支持所有 dilation 组合。
- P1：实现 `depthwise_conv2d_forward.cu`，对比 group 映射。
