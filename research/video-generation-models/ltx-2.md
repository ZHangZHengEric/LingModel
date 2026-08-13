# LTX-2 / 2.3：非对称双流音视频 Diffusion Transformer

更新日期：2026-07-20

## 一句话判断

LTX-2 是目前最适合学习原生音视频联合生成的开放实现：14B 视频流与 5B 音频流使用各自 causal VAE，通过每层的双向音视频 cross-attention、时间 RoPE 和跨模态 AdaLN 联合去噪。LTX-2.3 提供 22B 开发/蒸馏权重、两阶段超分和完整 LoRA/全量训练器。

## 高层架构

```mermaid
flowchart LR
  P["文字提示"] --> G["Gemma 3 多层特征 + thinking tokens"]
  V["视频"] --> VV["Video causal VAE"]
  A["音频"] --> AV["Audio causal VAE"]
  VV --> VS["14B Video Stream"]
  AV --> AS["5B Audio Stream"]
  G --> VS
  G --> AS
  VS <-->|"双向 AV Cross-Attention"| AS
  VS --> VD["Video VAE Decoder"]
  AS --> AD["Audio VAE + Vocoder"]
```

## 三个关键设计

### 分离 latent，不强求同一表示

视频 VAE 处理 `[B,3,T,H,W]`，空间压缩 32×、时间约 8×；音频 VAE 把双声道 mel 频谱压成 1D 时间 latent，再由 vocoder 转成 24 kHz 波形。分开表示允许视频用 3D RoPE、音频用 1D RoPE，也能分别选择压缩率。

### 非对称容量

视频的空间与时间信息密度更大，因此分配 14B；音频流约 5B。两个流共有 48 层深度但宽度不同，避免为了“统一”而让音频承担不必要的空间容量，或让视频被过窄的共享宽度限制。

### 每层双向交互

每个 block 依次执行：

1. 模态内 self-attention。
2. 对文本的 cross-attention。
3. 音频 ↔ 视频的双向 cross-attention。
4. FFN。

跨模态注意力只使用 1D 时间 RoPE，让撞击画面注意到同一时刻的音效，而不是试图把音频映射到二维像素位置。cross-modality AdaLN 还让一个流的门控受另一个流状态影响。

## 文本条件

Gemma 3-12B 不只取最后一层 embedding。LTX 汇聚多层特征，经投影与专用 connector 处理，并预测额外 `thinking tokens`。这为复杂镜头描述、语音内容、音素和情绪提供更丰富条件；主 Gemma 权重可冻结，连接层与生成模型联合训练。

## 生成过程

1. 初始化视频 latent 噪声和音频 latent 噪声。
2. 两个流在共享 diffusion timestep 下并行去噪。
3. self-attention 建模各自内部结构，AV cross-attention 每层交换同步信息。
4. modality-aware CFG 可分别调节视频、音频和联合条件强度。
5. 视频 VAE 解码画面，音频 VAE + vocoder 解码声音。
6. 生产 pipeline 可先低分辨率生成，再做空间超分；蒸馏版使用预定义少步 sigma。

## 如何训练与微调

官方训练器支持：

- 纯视频或音视频数据；样本按时长和分辨率分桶，并满足 VAE 的尺寸约束。
- full fine-tuning、LoRA 与 IC-LoRA。
- T2V/I2V、video-to-video、关键帧插值、audio-to-video、局部 retake、lip dub 等任务 pipeline。
- 32 GB 级显存使用 INT8/FP8 与 offload；标准配置建议 80 GB 以上。

基础训练逻辑是先有稳定的视频/音频 VAE和视频生成主干，再加入音频流与双向交互做联合训练。论文还描述从预训练视频 DiT 扩展音频分支，避免把视觉能力从零重学。最后通过蒸馏、超分和 IC-LoRA 形成生产版本。

## 研究价值与局限

它公开到 block、VAE、text connector、量化和训练器，是音视频联合建模的最佳代码参考之一。缺点是模型很大，完整联合训练昂贵；开源不等于训练数据开放，实际复现基础质量仍受数据和算力限制。

## 主要资料

- [LTX-2 技术报告](https://arxiv.org/abs/2601.03233)
- [LTX-2 官方仓库](https://github.com/Lightricks/LTX-2)
- [LTX-Core 架构说明](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/README.md)
- [LTX Trainer](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-trainer/README.md)
- [LTX-Video 技术报告](https://arxiv.org/abs/2501.00103)
