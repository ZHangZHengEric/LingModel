# 主流视频生成模型：技术路线图解

更新日期：2026-07-20

这组文档按“视频怎样被表示、生成、控制和训练”组织，而不是按厂商做产品介绍。读完后应能看懂 Video VAE、spacetime patch、DiT/MMDiT、Flow Matching、时空注意力、音视频 cross-attention、I2V/inpainting、训练 curriculum、RLHF、蒸馏和 sequence parallel。

当前榜单和具体模型见 [头部视频生成模型分析](../video-generation-models/README.md)。闭源头部系统没有公开的结构不会在这里被猜测；路线说明优先引用论文、官方仓库和模型卡。

## 一张图看完整链路

```mermaid
flowchart LR
  A["文本、图片、视频、音频、mask、轨迹"] --> B["条件编码与角色绑定"]
  X["训练视频"] --> C["时空 Video VAE / Video Tokenizer"]
  C --> D["连续 latent 或离散 token"]
  B --> E{"生成主干"}
  D --> E
  E -->|"Diffusion / Flow"| F["Video DiT / MMDiT"]
  E -->|"Next-token"| G["自回归 Transformer"]
  F --> H["视频 latent"]
  G --> H
  H --> I["VAE / Tokenizer Decoder"]
  I --> J["基础视频"]
  J --> K["超分、插帧、声音、后处理"]
  K --> L["成片"]
```

## 视频比图片多了什么

图片只需在 `(H,W)` 上保持空间结构；视频还要在 `T` 上维持：

- 运动连续性和速度。
- 对象身份、遮挡后重现与状态变化。
- 镜头运动、景别变化与多镜头叙事。
- 声音事件、对白嘴型和节奏同步。
- 更长序列导致的显存、通信和推理成本。

因此视频生成不是简单地独立生成很多张图片。模型必须在压缩表示中仍保留运动，并让注意力看到足够的时间范围。

## 阅读顺序

| 文档 | 核心问题 |
|---|---|
| [01｜共同积木](01-common-building-blocks.md) | Video VAE、文本编码器、DiT、采样器和超分分别做什么？ |
| [02｜潜空间扩散与 Flow](02-latent-diffusion-and-flow.md) | 如何从整段时空噪声变成连续视频？ |
| [03｜时空 Transformer 与注意力](03-spatiotemporal-transformers.md) | 全注意力、分解注意力、窗口和稀疏注意力怎样取舍？ |
| [04｜条件控制与任务统一](04-conditioning-and-unified-tasks.md) | T2V、I2V、参考、扩展与编辑怎样共用主干？ |
| [05｜音视频联合生成](05-joint-audio-video-generation.md) | 视频和声音是先后生成，还是在双流模型中联合生成？ |
| [06｜数据、标注与训练课程](06-data-captioning-and-curriculum.md) | 数据如何清洗、caption、分桶并逐级训练？ |
| [07｜后训练、偏好与蒸馏](07-post-training-preference-and-distillation.md) | SFT、RLHF、奖励模型与少步蒸馏分别解决什么？ |
| [08｜长视频、多镜头与世界模型](08-long-video-multishot-and-world-models.md) | 为什么几十秒仍难，如何扩展上下文与保持状态？ |
| [09｜训练和部署效率](09-training-and-inference-efficiency.md) | 压缩、并行、稀疏、量化、缓存与超分怎样组合？ |
| [10｜路线对比与训练蓝图](10-route-comparison-and-training-blueprint.md) | 如何选路线并组织一个实际可训练的系统？ |

## 先建立五个判断原则

1. **高分辨率输出不等于主干直接生成高分辨率所有帧。** 常见方案是低分辨率全时序 + 超分 + 插帧。
2. **原生音频不自动等于音视频共享一个 token 序列。** 双流 cross-attention 也属于联合生成。
3. **统一任务不等于所有任务完全相同。** 主干可共享，但不同任务仍可能有专用 adapter、mask、端点或 checkpoint。
4. **世界模型是能力方向，不是物理正确性的保证。** 视频分布模型会涌现部分对象持久性，但仍可能违反因果和守恒。
5. **榜单评的是系统输出。** prompt rewrite、采样步数、声音、超分、审核和后处理都会影响盲选。

## 主要资料入口

- [Sora：Video generation models as world simulators](https://openai.com/index/video-generation-models-as-world-simulators/)
- [Movie Gen](https://ai.meta.com/research/publications/movie-gen-a-cast-of-media-foundation-models/)
- [Seedance 2.0](https://arxiv.org/abs/2604.14148)
- [SkyReels V4](https://arxiv.org/abs/2602.21818)
- [LTX-2](https://arxiv.org/abs/2601.03233)
- [Wan 2.2](https://github.com/Wan-Video/Wan2.2)
- [HunyuanVideo 1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- [VBench](https://github.com/Vchitect/VBench)
- [Artificial Analysis 视频评测方法](https://artificialanalysis.ai/video/methodology)
