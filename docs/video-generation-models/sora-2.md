# Sora 2：时空 latent patch 路线演进出的音视频模型

更新日期：2026-07-20

## 一句话判断

Sora 2 仍在 Arena 文生视频前五，但 Sora 产品已于 2026-04-26 停止提供。OpenAI 对第一代 Sora 公开了“时空压缩 + spacetime patches + diffusion transformer”的核心路线；Sora 2 确认加入同步音频、更强物理与可控性，但没有公布第二代的完整结构。

## 榜单与状态

- `sora-2-pro`：1366±8，Arena T2V Lab Rank 5。
- 官方将 Sora 2 描述为视频与音频生成模型，支持对白、音效和背景声。
- Sora 产品已停止提供，因此榜单成绩是仍被保留的历史模型快照，不代表当前可采购服务。

## Sora 已公开的核心结构

第一代技术报告公开了三层关键表示：

```mermaid
flowchart LR
  V["任意分辨率、时长和宽高比的视频/图片"] --> C["时空压缩网络"]
  C --> P["Spacetime latent patches"]
  P --> D["文本条件 Diffusion Transformer"]
  D --> R["去噪后的 latent patches"]
  R --> X["解码为视频"]
```

### 时空压缩

视频先被压到空间和时间都更小的 latent。这样 Transformer 不需要直接处理每个 RGB 像素和每一帧。

### Spacetime patches

压缩 latent 再被切成时空 patch，作为 Transformer token。图片被视为时间长度为 1 的视频，因此不同分辨率、时长和宽高比可以在同一表示中训练。

### Diffusion Transformer

训练时给 clean patch 加噪，网络读取噪声 patch、扩散时间和文字条件，预测干净 patch 或等价参数化。推理从随机 patch 网格开始多步去噪，网格形状决定输出时长与画幅。

## Sora 2 改变了什么

官方确认 Sora 2 在 Sora 基础上提升：

- 物理准确度与对象状态变化。
- 画面清晰度、提示词服从与风格范围。
- 同步对白、音效和环境声。

但以下内容没有公开：音频 codec、音视频是单流还是双流、参数量、第二代 VAE、噪声/流目标、最大上下文和后训练方法。不能因为 Sora 1 是视频 diffusion transformer，就断言 Sora 2 的音频也用同一 diffusion token 网格。

## 如何训练

Sora 公开的一代训练逻辑是：

1. 训练视频压缩网络与解码器。
2. 将图片和视频统一成可变形状的 spacetime patch 序列。
3. 对互联网规模、不同分辨率/时长/画幅的数据做文本条件扩散预训练。
4. 使用更详细的 caption 提高文字与动作对齐。
5. 随规模扩大，模型出现一定的 3D 一致性、对象持久性和简单世界交互能力。

Sora 2 官方只说继续扩大视频预训练与后训练，并未给出训练预算或损失。它的“世界模拟”是通过预测视觉分布涌现出的能力，不等于显式构建 3D 引擎、物体图或牛顿方程。

## 局限

第一代技术报告已承认物理错误、因果混淆、对象形变和长时一致性失败。Sora 2 改善但没有消除这些问题。另一个现实边界是产品已经下线，因此今天学习它主要是理解“视觉数据 patch 化并规模化”的路线，而不是做服务选型。

## 主要资料

- [OpenAI：Sora 2](https://openai.com/index/sora-2/)
- [Sora 2 System Card](https://openai.com/index/sora-2-system-card/)
- [Video generation models as world simulators](https://openai.com/index/video-generation-models-as-world-simulators/)
- [Arena Text-to-Video](https://arena.ai/leaderboard/text-to-video?rankBy=labs)
