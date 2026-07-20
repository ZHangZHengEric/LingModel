# Muse Video：Meta 新一代原生音频视频模型

更新日期：2026-07-20

## 一句话判断

Muse Video 在 2026-07-05 的 Arena 文生视频榜位列 Lab Rank 3，但仍是预览模型。Meta 只确认它与 Muse Image 共享预训练基础、支持原生音频并强调画质和时间一致性；具体生成网络、训练目标和音视频耦合方式尚未公开。

## 榜单与发布状态

- Arena T2V：1459±15，Lab Rank 3，Preliminary。
- Meta 于 2026-07-07 公开预览，尚未像 Muse Image 一样全面上线。
- 官方主动承认音画同步与快速物理运动仍有差距。

## 可以确认的系统关系

Muse Image 与 Muse Video 是 Meta Superintelligence Labs 的首批媒体生成模型。官方说两者建立在相同的 pretraining base 上，因此可以确认它们共享某种媒体理解与生成基础，但不能确认共享所有权重或视觉解码器。

```text
共享媒体预训练基础
├── Muse Image：图片生成、编辑、工具调用与自我修正
└── Muse Video：视频 + 原生音频、时间一致性
```

Muse Image 已公开 Agent 式工具使用、搜索、代码、自我修正和 test-time compute scaling；Muse Video 的发布段落没有声明这些机制已经用于视频。因此不能把图片分支的 Agent 流程直接复制成 Muse Video 的架构结论。

## 视频如何产生

官方没有披露从文本到视频 latent、再到像素与波形的步骤。能够确认的只有：

- 生成结果包含原生音频。
- 模型以提示词遵循、视觉保真和时间一致性为目标。
- 当前评测是整段可见输出的人类偏好，而不是单独的视觉主干测试。

以下关键问题仍未知：

- 视频是扩散、Flow Matching 还是其他生成动力学。
- 音频和视频是单流 token、双流 cross-attention，还是共享上层条件后分别生成。
- 是否使用 3D VAE、离散视频 tokenizer 或多级超分。
- 参数量、最大时长、分辨率和训练数据规模。

## 如何训练

Meta 只确认共享预训练基础和原生音频。合理的学习框架是“跨媒体预训练 → 视频/音频任务训练 → 偏好与安全后训练”，但除第一项的家族关系外，其余具体实现尚无官方细节。

可作为背景但不能当成 Muse Video 结构的，是 Meta 的 Movie Gen 研究：Movie Gen 使用 30B Transformer、73K 视频 token 上下文、16 秒 16 FPS 训练，并分别研究视频生成、个性化、编辑和视频到音频。它说明 Meta 已有大规模媒体预训练、数据整理和音频生成积累，但 Muse 是否沿用 Movie Gen 的 latent 和 block 并未公开。

## 研究价值

Muse Video 的价值是验证“共享图片与视频预训练基础 + 原生音频”可以进入真人盲选头部。当前它不适合用来学习可复现实现；若要理解 Meta 已公开的训练方法，应先读 Movie Gen，再把 Muse 视为新的产品级结果，而不是直接等同于 Movie Gen 2。

## 主要资料

- [Meta：Introducing Muse Image and Muse Video](https://ai.meta.com/blog/introducing-muse-image-muse-video-msl/)
- [Meta Movie Gen 研究](https://ai.meta.com/research/publications/movie-gen-a-cast-of-media-foundation-models/)
- [MovieGenBench 官方仓库](https://github.com/facebookresearch/moviegenbench)
- [Arena Text-to-Video](https://arena.ai/leaderboard/text-to-video?rankBy=labs)
