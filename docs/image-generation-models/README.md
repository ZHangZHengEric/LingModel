# 头部图片生成模型：结构与生成方式分析

更新日期：2026-07-20

配套原理教程见 [主流图片生成模型技术路线图解](../image-generation-technical-routes/README.md)，其中按扩散、DiT/Flow、自回归、像素空间、Agent、控制编辑与蒸馏逐层讲解。

## 结论先行

当前头部图片模型已经分化成三条明显路线：

1. **端到端统一多模态模型**：把理解、推理、生成和编辑放进同一模型或同一 token 空间。代表是 HiDream-O1、Gemini Image、GPT Image；但后两者的底层网络没有完整公开。
2. **规划器或 Agent + 图片渲染器**：先搜索、推理、写代码或生成结构化布局，再渲染、检查和修改图片。代表是 Reve 2.1、Muse Image，以及 ChatGPT Images 2.0 的 Thinking 模式。
3. **显式扩散生成器**：从随机噪声出发，通过多步去噪生成图片。MAI-Image-2.5 明确公开了 diffusion + flow matching；Cosmos3 则公开了自回归推理塔与扩散生成塔组成的 Mixture-of-Transformers。

这些路线并不互斥。一个产品级“图片模型”可能同时包含推理模型、搜索工具、提示词改写器、扩散渲染器、安全分类器和水印系统。榜单测到的是整个可见系统的输出质量，不一定只是底层像素生成网络的能力。

## 本次分析范围

模型版本按两个真人盲选榜在 2026-07-20 前后的头部结果选取，并将同一家族的 High/Medium、Lite/标准版合并分析：

| 模型家族 | 入选理由 | 结构披露程度 | 单独文档 |
|---|---|---|---|
| GPT Image 2 | Artificial Analysis 与 Arena.ai 综合第一 | 低 | [GPT Image 2](gpt-image-2.md) |
| MAI-Image-2.5 | Artificial Analysis 前二、Arena 生成与编辑头部 | 中 | [MAI-Image-2.5](mai-image-2-5.md) |
| HiDream-O1 | Artificial Analysis 前三；另有领先开放权重版本 | 高 | [HiDream-O1](hidream-o1-image.md) |
| Nano Banana 2 / Lite | Google 头部原生多模态图片家族 | 中低 | [Nano Banana 2](nano-banana-2.md) |
| Reve 2.x | Arena.ai 第二，布局式生成路线有明确公开说明 | 中 | [Reve 2.x](reve-2.md) |
| Muse Image | Arena.ai 头部，代表 Agent 化图片生成 | 中低 | [Muse Image](muse-image.md) |
| Cosmos3-Super-Text2Image | Artificial Analysis 头部开放权重模型 | 高 | [Cosmos3-Super-Text2Image](cosmos3-super-text2image.md) |

榜单快照来源：

- [Artificial Analysis Text-to-Image Leaderboard](https://artificialanalysis.ai/image/leaderboard/text-to-image)
- [Artificial Analysis Image Editing Leaderboard](https://artificialanalysis.ai/image/leaderboard/editing)
- [Arena.ai Text-to-Image Leaderboard](https://arena.ai/leaderboard/text-to-image)

榜单会持续变化。Elo 只表示在对应盲选样本和投票人群中的偏好，不等于事实准确性、版权风险、可部署性或单位成本。

## 横向结构比较

| 模型 | 已确认的核心路线 | 图片如何产生 | 是否先规划/推理 | 是否开放权重 |
|---|---|---|---|---|
| GPT Image 2 | 未公开底层结构；原生生成与编辑系统 | 官方未披露从内部表示到像素的算法 | ChatGPT Thinking 模式会搜索、推理并组织任务 | 否 |
| MAI-Image-2.5 | 扩散模型 + flow matching | 随机噪声经过连续流场引导和迭代去噪成为图片 | 产品称具备视觉推理，但未公开独立规划器 | 否 |
| HiDream-O1 | Pixel-level Unified Transformer / pixel-space DiT | 直接对带噪像素 patch 做 flow matching，预测干净图片 patch | 外置 Reasoning-Driven Prompt Agent | 8B 版本开放；榜单 1.5 版本细节未公开 |
| Nano Banana 2 | 基于 Gemini 3 Flash 的原生多模态推理模型 | 底层图片解码/去噪机制未公开 | Thinking 可产生中间“思考图片”，并可调用搜索 | 否 |
| Reve 2.x | Large Layout Model + 原生 4K renderer | 先生成层级化布局，再把布局渲染成像素 | 是，布局就是显式中间表示 | 否 |
| Muse Image | Agentic image generation system | 生成草稿后可局部编辑、重画或换策略；底层采样器未公开 | 是，可搜索、写代码、自检和多轮修正 | 否 |
| Cosmos3-Super-T2I | 64B Mixture-of-Transformers：AR + diffusion tower | 扩散 Transformer 对连续视觉 token 迭代去噪 | AR 部分负责推理；可选 agentic upsampling | 是，OpenMDW-1.1 |

## 如何理解“结构没有公开”

对闭源模型，公开资料常常只足以确认产品工作流，例如“支持原生多模态”“会先思考”“可以搜索并编辑”。这些信息不能推出它一定采用 diffusion、autoregressive image tokens、VAE、DiT 或某种特定视觉 tokenizer。

因此各文档使用以下证据等级：

- **确认**：官方论文、模型卡、代码或 API 文档直接说明。
- **系统级确认**：可确认产品调用顺序，但不能确认底层网络。
- **未知**：厂商尚未公开；不根据旧一代模型或行业惯例补猜。

## 总体判断

- 想研究**完整可复现架构**：先看 HiDream-O1 和 Cosmos3。
- 想研究**传统扩散模型如何进化到生产编辑系统**：看 MAI-Image-2.5。
- 想研究**结构化可控生成**：看 Reve 的布局中间表示。
- 想研究**Agent 如何提升图片质量**：看 Muse Image、Nano Banana 2 Thinking 和 ChatGPT Images Thinking。
- 想选实际效果最强的闭源服务：榜单支持先测试 GPT Image 2，再用 MAI、Nano Banana、Reve 或 Muse 做同提示词盲测；不要只根据架构判断成品质量。
