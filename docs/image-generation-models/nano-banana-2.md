# Nano Banana 2 / Lite：结构与图片生成方式

更新日期：2026-07-20

## 一句话判断

Nano Banana 2（Gemini 3.1 Flash Image）和 Nano Banana 2 Lite（Gemini 3.1 Flash-Lite Image）属于原生多模态 Gemini 推理模型：同一对话接口可以理解文本和图片并输出文本与图片，还能先“思考”、调用网页与图片搜索、处理多张参考图。但 Google 没有公开其图片 token、解码器、扩散过程或参数量，不能把它简单归类为公开意义上的 DiT 或自回归图片模型。

## 版本与榜单关系

- `Nano Banana 2 Lite / Gemini 3.1 Flash-Lite Image`：Artificial Analysis 文生图榜第 4。
- `Nano Banana 2 / Gemini 3.1 Flash Image`：Artificial Analysis 文生图榜第 6、编辑榜第 3。
- `Nano Banana Pro / Gemini 3 Pro Image`：编辑榜第 5；本文主要用于说明同一家族的高质量分支。

来源：[Artificial Analysis 文生图榜](https://artificialanalysis.ai/image/leaderboard/text-to-image)、[编辑榜](https://artificialanalysis.ai/image/leaderboard/editing)。

## 已公开的模型关系

Google 模型卡给出的继承链是：

`Gemini 3 Pro reasoning foundation → Gemini 3 Flash → Gemini 3.1 Flash Image`

Lite 分支是：

`Gemini 3.1 Flash-Lite → Gemini 3.1 Flash-Lite Image`

Gemini 3.1 Flash Image 被描述为 natively multimodal reasoning model，能接收文本和图片，并在响应中交错输出文本和图片。训练使用 Google TPU、JAX 和 ML Pathways。

来源：[Gemini 3.1 Flash Image model card](https://deepmind.google/models/model-cards/gemini-3-1-flash-image/)、[Gemini 3 Flash model card](https://deepmind.google/models/model-cards/gemini-3-flash/)、[Flash-Lite Image model card](https://deepmind.google/models/model-cards/gemini-3-1-flash-lite-image/)。

## 系统级生成流程

### 普通生成

`文本/图片上下文 → Gemini 原生多模态理解 → 可选 thinking → 图片生成 → 文本 + 图片响应 → SynthID 水印`

“原生多模态”表示输入、推理和输出属于统一 Gemini 产品模型，而不是先让外部 LLM 写 prompt 再调用一个对用户完全独立的 Imagen API。不过这仍不能证明所有模态共享每一层参数，也不能说明图片最后如何从 token 还原成像素。

### Thinking 模式

Google 开发文档说明，Gemini 3 图片模型可以在最终输出前生成中间“thought images”，用来反复修正构图。这些中间图在后端可见，不作为最终输出计费。

`需求 → 文字推理 → 中间思考图片 → 检查约束/构图 → 再生成或编辑 → 最终图片`

它更像显式视觉草稿循环，而不是单次 prompt 到图片。

### Search grounding

Gemini 3.1 Flash Image 可以把 Google Web Search 与 Image Search 的结果作为实时文本和视觉上下文：

`用户请求 → 判断是否搜索 → 获取网页事实和参考图片 → 推理整合 → 生成有事实依据的图片`

这解释了它在时事对象、真实物种、信息图和知识型视觉任务上的优势。搜索质量属于完整系统能力，不应归因给纯图片解码器。

### 多参考图编辑

公开 API 文档给出的 3.1 Flash Image 上限是最多保持 4 个角色的相似性、最多 10 个物体的高保真参考；模型在多轮对话里既能生成也能编辑。Lite 更偏向低成本、高吞吐，但在小字、角色一致性、局部定位和 doodle 编辑上有公开限制。

来源：[Gemini API image generation guide](https://ai.google.dev/gemini-api/docs/image-generation)、[Gemini 3.1 Flash Image API page](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-image)。

## 底层结构：已知和未知

### 可以确认

- 基于 Gemini 3 Flash / Flash-Lite 的原生多模态推理基础。
- 统一 API 中支持文本、图片输入和文本、图片输出。
- 支持 thinking、搜索 grounding、多轮编辑和多参考图。
- 使用 TPU、JAX、ML Pathways 训练。

### 尚未公开

- 图片由 autoregressive visual tokens 还是 diffusion/flow matching 生成；
- 是否有 VAE、视觉 tokenizer、独立 renderer 或多塔结构；
- 参数量、图片生成部分的层数、训练数据规模和采样步数；
- 中间 thought images 与最终 renderer 是否由同一组权重产生；
- Nano Banana 2 与 Lite 在结构上是缩小主干、蒸馏还是不同解码路径。

## 为什么表现靠前

它的竞争力更适合从“端到端工作流”理解：

- Gemini 本身先理解复杂自然语言、真实世界知识和参考图；
- thinking 允许用额外推理预算检查结果；
-搜索提供实时事实与视觉参考；
- 多轮对话保留之前图片与修改意图；
- 生成器强化了图片内文字、多语言、人物和物理合理性。

这也是它与传统“一段 prompt + 固定扩散采样器”的最大区别。

## 研究价值与限制

Nano Banana 适合研究原生多模态产品架构、视觉思考和 search-grounded generation，不适合做底层网络复现。若论文或第三方文章把它直接称为某种具体 DiT，只要没有 Google 一手资料支撑，都应标记为推测。

## 主要资料

- [Google DeepMind：Gemini 3.1 Flash Image model card](https://deepmind.google/models/model-cards/gemini-3-1-flash-image/)
- [Google DeepMind：Nano Banana 2 模型页](https://deepmind.google/models/gemini-image/flash/)
- [Google AI：Gemini image generation guide](https://ai.google.dev/gemini-api/docs/image-generation)
- [Google：Nano Banana 2 开发者发布说明](https://blog.google/innovation-and-ai/technology/developers-tools/build-with-nano-banana-2/)
