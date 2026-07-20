# GPT Image 2：结构与图片生成方式

更新日期：2026-07-20

## 一句话判断

GPT Image 2 是当前综合盲测领先的闭源图片生成与编辑模型，但 OpenAI 没有公开其参数量、是否采用扩散、视觉 tokenizer、VAE、网络层数或具体采样算法。能确认的是产品级流程、输入输出能力、Thinking 模式的推理与工具链，以及高保真图片编辑机制。

## 榜单位置

- Artificial Analysis 文生图榜：`GPT Image 2 (high)` 排名第 1。
- Artificial Analysis 编辑榜：`GPT Image 2 (high)` 排名第 1。
- Arena.ai：`gpt-image-2 (medium)` 排名第 1。

来源：[Artificial Analysis 文生图榜](https://artificialanalysis.ai/image/leaderboard/text-to-image)、[编辑榜](https://artificialanalysis.ai/image/leaderboard/editing)、[Arena.ai](https://arena.ai/leaderboard/text-to-image)。名次是动态快照。

## 官方确认了什么

OpenAI 将 GPT Image 2 定义为可同时执行文生图和图片编辑的最新图片模型。Image API 可以直接选择 `gpt-image-2`；Responses API 则把图片生成作为对话中的工具，支持多轮编辑、根据上下文自动决定生成或编辑，以及流式返回中间图片。

官方还确认：

- 文本输入，图片输入与图片输出。
- 编辑时所有图片输入固定按高保真方式处理，不能降低 `input_fidelity`。
- 可以在一次编辑中接受多张参考图，并可使用 mask 做局部编辑。
- 可流式返回 0～3 张 partial images。
- 支持多种任意分辨率约束，最长边不超过 3840 像素；2K 以上仍标记为实验性输出区间。
- ChatGPT Images 2.0 的 Thinking 模式可以接入实时搜索、推理栈和多图生成，把简单需求扩展成经过研究和规划的最终视觉结果。

来源：[OpenAI Image generation guide](https://developers.openai.com/api/docs/guides/image-generation)、[GPT Image 2 模型页](https://developers.openai.com/api/docs/models/gpt-image-2)、[ChatGPT Images 2.0 System Card](https://deploymentsafety.openai.com/chatgpt-images-2-0/chatgpt-images-2-0.pdf)。

## 可确认的生成流程

### API 直接生成

`文本提示词 → GPT Image 2 内部生成过程 → partial images（可选）→ 最终图片 → 输出安全检查`

API 文档把生成成本计为文本输入、图片输入和图片输出 token，但“按 token 计费”不能证明底层一定是自回归图片 token 模型。

### 图片编辑

`提示词 + 一张或多张高保真参考图 + 可选 mask → 语义理解与区域约束 → 新图片 → 输出安全检查`

这里可以确认模型会处理完整高保真输入图并生成新的结果；无法确认它是在像素空间、VAE latent 空间还是其他内部表示中完成编辑。

### ChatGPT Thinking 模式

`用户需求 → 推理/任务规划 → 可选实时搜索 → 一次或多次图片生成 → 组织最终结果`

这是**系统级工作流**，不等于 GPT Image 2 单个神经网络内部包含搜索器或浏览器。

## 底层结构：哪些是未知的

截至本文日期，OpenAI 没有公开以下信息：

- diffusion、flow matching 或 autoregressive image tokens 中的哪一种是核心生成算法；
- 是否使用 VAE、视觉 tokenizer 或独立图片解码器；
- 参数量、Transformer 层数、注意力形式和训练分辨率阶段；
- GPT Image 2 与旧 GPT-4o 原生图片生成、GPT Image 1.5 的架构继承关系。

因此，不能把 2025 年 GPT-4o 图片系统卡中“原生于 omnimodal GPT-4o”的表述直接套到 GPT Image 2，也不能把更早的 DALL·E 2 扩散架构或 Image GPT 自回归架构当成 GPT Image 2 的结构。

## 为什么榜单表现强

从官方能力和榜单分类表现，可以较可靠地把优势归因到以下**可观察能力**，而不是某个未公开结构：

- 复杂提示词约束和密集场景的遵循能力；
- 长文本、多语言文字、海报和信息图布局；
- 参考图高保真处理和多轮编辑；
- ChatGPT 产品层的推理、搜索和上下文记忆；
- 更大范围的分辨率与宽高比控制。

OpenAI 自己仍列出文字精确放置、跨多次生成的角色一致性、布局敏感构图和复杂请求延迟等限制。

## 研究价值

GPT Image 2 更适合作为“闭源能力上限”和系统设计案例，而不是可复现架构样本。研究它时应把两个对象分开：

1. **GPT Image 2 模型**：负责原生生成与编辑，内部结构未公开。
2. **ChatGPT Images 系统**：在模型外加入推理、搜索、多轮上下文、安全审核和来源标记。

## 主要资料

- [OpenAI：Image generation guide](https://developers.openai.com/api/docs/guides/image-generation)
- [OpenAI：GPT Image 2 model](https://developers.openai.com/api/docs/models/gpt-image-2)
- [OpenAI：Introducing ChatGPT Images 2.0](https://openai.com/index/introducing-chatgpt-images-2-0/)
- [OpenAI：ChatGPT Images 2.0 System Card](https://deploymentsafety.openai.com/chatgpt-images-2-0/chatgpt-images-2-0.pdf)
