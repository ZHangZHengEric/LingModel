# 09｜训练与推理效率：压缩、并行、稀疏和级联

## 1. 成本从哪里来

视频生成成本近似受以下因素共同影响：

```text
时长 × FPS × 分辨率 × token 密度 × 模型参数 × 采样步数
```

训练还要保存梯度和优化器状态；推理要保存 KV/attention 中间量。任何单项翻倍都可能通过 attention 与通信带来超过线性的成本。

## 2. 先减少 token

### 更强 Video VAE

Wan 2.2 的 5B 模型使用 `4×16×16` VAE 压缩，patchify 后达到 `4×32×32`。LTX 使用约 8× 时间、32× 空间压缩。强压缩是最直接的加速，但重建上限会成为生成上限。

### 低清主干 + 超分

先在小网格解决构图和运动，再用空间超分与帧插值补密度。它比让最大 DiT 在每一步处理 1080p/32FPS 全序列便宜得多。

## 3. 减少 attention

- FlashAttention：不显式存完整 attention matrix，降低显存 IO。
- Window/tile：限制局部范围。
- Sparse/selective：只选择重要 KV block。
- Caching：相邻 diffusion step 的特征相似时复用中间结果。
- MoE：Wan 2.2 每一步只激活一个噪声阶段专家。

稀疏并非免费：选择/路由、kernel 和多卡通信如果实现不好，理论 FLOPs 降了但墙钟时间不降。

## 4. 分布式训练

| 技术 | 主要切什么 | 解决什么 |
|---|---|---|
| Data Parallel | batch | 吞吐 |
| FSDP / ZeRO | 参数、梯度、优化器 | 模型状态显存 |
| Tensor Parallel | 线性层/heads | 单层过宽 |
| Sequence/Context Parallel | 时空 token | attention 激活与长序列 |
| Pipeline Parallel | 层 | 超深模型 |

实际系统常组合 FSDP + sequence parallel + gradient checkpointing。视频 bucket 大小不一，还需按 token 数做动态 batch 和负载平衡。

## 5. 训练吞吐优化

- 预计算 VAE latent 和文本 embedding。
- VAE 编码与训练异步流水。
- mixed precision：BF16/FP8，但 VAE 和 normalization 的部分计算保留高精度。
- gradient accumulation 适配长序列小 batch。
- 按 token 数而不是样本数定义 batch。
- Muon/AdamW 等优化器需结合收敛与通信成本评估；HunyuanVideo 1.5 使用 Muon。

## 6. 推理优化

### 蒸馏

CFG distill 省掉双 forward，step distill 减少时间步。

### 量化与 offload

FP8/INT8 权重、CPU/disk offload 和分块 VAE decode 能让大模型在消费级 GPU 运行，但会增加传输延迟。LTX-2.3 和 HunyuanVideo 提供相应路径。

### Tiling

空间或时间分块解码降低峰值显存，必须有 overlap 与 blend，避免接缝、闪烁和音频断裂。

### 并行候选

生成多个候选应并行 batch，而不是串行重复；但如果显存导致每个样本降分辨率，质量/吞吐需要联合测量。

## 7. 公平的速度报告

至少报告：GPU、精度、模型版本、时长、FPS、分辨率、步数、CFG forward 数、是否蒸馏、是否超分/插帧、是否包含 VAE 和加载时间。只说“30 秒生成一段视频”几乎没有可比性。

## 资料

- [Wan 2.2](https://github.com/Wan-Video/Wan2.2)
- [HunyuanVideo 1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- [LTX-2 官方仓库](https://github.com/Lightricks/LTX-2)
- [Open-Sora 2.0](https://arxiv.org/abs/2503.09642)
