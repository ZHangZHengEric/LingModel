# Muse Image：结构与图片生成方式

更新日期：2026-07-20

## 一句话判断

Muse Image 更准确的定位是“Agent 化图片生成系统”，而不是只运行一次的像素生成器。它会调用网页搜索和代码执行，生成草稿后自我检查，并在局部编辑、整图重画或换用工具之间选择；增加推理和视觉生成的 test-time compute 会继续提高质量。底层 renderer 的参数量和生成算法尚未公开。

## 榜单位置

Arena.ai 在 2026-07-10 的榜单中将 `muse-image` 列在模型头部，模型排名落在第 3～4 区间。Meta 发布时报告它在 2026-07-05 的 Arena 快照中，文生图、单图编辑和多图编辑均为第 2。

来源：[Arena.ai](https://arena.ai/leaderboard/text-to-image)、[Meta 技术发布说明](https://ai.meta.com/blog/introducing-muse-image-muse-video-msl/)。快照日期不同，名次不能直接混为同一天结果。

## 系统结构

Meta 公布了四个关键部分：

1. **Muse Image 生成与编辑模型**：理解复杂指令、编辑图片并组合多张参考图。
2. **Muse Spark 集成**：两个模型可以共享工具并联合规划媒体任务。
3. **工具层**：网页搜索和代码执行。
4. **自我修正循环**：模型检查草稿，再决定局部改、重新生成或换方法。

Meta 还说明 Muse Video 与 Muse Image 使用相同 pretraining base，但没有进一步给出该基础模型的网络形式。

## 图片生成过程

### 普通 Agent 流程

`用户请求 → Muse Image/Muse Spark 规划 → 可选搜索或写代码 → 图片草稿 → 自检 → 局部编辑/重画/再调用工具 → 最终图片`

这与传统固定采样管线不同：推理轨迹可以根据草稿质量动态分支，生成步骤的数量也不是固定一次。

### 搜索工具

对于当前事件、真实物体或知识密集提示词，Muse Image 可以先搜索网页，获取实时事实和视觉参考，再把检索结果作为生成条件。Meta 的内部消融显示搜索提高了这类任务准确率。

`提示词 → 搜索查询 → 文本/视觉检索结果 → grounded generation`

### 代码工具

在强化学习期间，模型学习编写并执行代码，生成精确的图表、公式图形和 QR code，然后把程序渲染结果作为图片条件继续创作。也就是说，某些像素不是模型“凭感觉画”出来，而是由确定性代码先生成，再被排版进整体图片。

`需求 → 生成代码 → 执行并渲染精确图形 → 把图形作为参考 → 媒体生成器完成视觉整合`

### 自我修正

模型可以：

- 小错误：对当前图片做局部编辑；
- 大范围错误：从头生成；
- 事实或几何问题：改用搜索或代码工具；
- 多轮任务：保持编辑上下文继续迭代。

Meta 称这种策略选择是在强化学习中因为能获得更高奖励而涌现出来的，并非写死的规则树。

### test-time compute scaling

Muse Image 增加推理预算后会产生更多 reasoning token、工具调用和自我修正步骤。Meta 报告人类偏好 Elo 随测试时计算量近似对数线性提升；单纯 Best-of-N 多生成再挑选会较早饱和，而有目的的推理和工具使用扩展得更好。

## 已知结构与未知结构的边界

### 可以确认

- 它是 Agentic image generation 系统。
- 支持搜索、代码、自我修正、多参考图和多轮编辑。
- 通过强化学习学会工具使用和自我修正策略。
- 推理 token 与视觉生成 token 的总测试时计算量会影响质量。
- 输出带有 Meta Content Seal 隐形来源水印。

### 尚未公开

- 底层图片 renderer 是 diffusion、flow matching 还是 autoregressive visual token 模型；
- Muse Image 与 Muse Spark 的参数共享和调用协议；
- 参数量、视觉 tokenizer、VAE、采样步数和训练数据规模；
- 自我评分器是同一模型反思、独立 critic，还是混合机制；
- Muse Video 共用的 pretraining base 到底共享哪些层。

## 为什么榜单表现强

Muse Image 的优势来自“给模型第二次机会”：第一次草稿不准确时，它不必立即返回，而能搜索、计算、检查和修补。对海报、数学图、事实型图片和多参考组合，这种动态流程可以显著降低一次采样的偶然错误。

但这也意味着比较时必须记录推理预算、工具开关和生成次数。关闭搜索与自我修正的 Muse Image，和开启完整 Agent 流程的 Muse Image，并不是同一个系统条件。

## 研究价值与限制

Muse Image 是研究 test-time compute 如何扩展到视觉生成的好案例。它展示了“更强图片模型”不一定只来自更大的 renderer，也可以来自可搜索、可编程、可反思的生成循环。

由于底层权重和 renderer 架构没有公开，它目前更适合研究系统设计和评测协议，而不是复现神经网络。

## 主要资料

- [Meta AI：Introducing Muse Image and Muse Video](https://ai.meta.com/blog/introducing-muse-image-muse-video-msl/)
- [Meta：Introducing Muse Image in Meta AI](https://about.fb.com/news/2026/07/introducing-muse-image-meta-ai/)
