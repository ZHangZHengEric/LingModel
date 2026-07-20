# Reve 2.x：结构与图片生成方式

更新日期：2026-07-20

## 一句话判断

Reve 2.0/2.1 的关键不是公开某个 DiT 变体，而是在提示词与像素之间加入层级化、可读写的 layout 中间表示。Large Layout Model 先把图片规划成带位置、尺寸、局部描述、颜色和参考图的结构化区域，再交给专用 renderer 生成原生 4K 像素；编辑时可以只改某个区域。

## 榜单位置

- Arena.ai：`Reve 2.1` 排名第 2。
- Artificial Analysis：`Reve 2.0` 排名第 7。

版本差异主要来自榜单收录时间。Reve 2.1 在 2026-07-09 发布，官方称其提升布局规划、外语文字和原生 4K 精细度。

来源：[Arena.ai 文生图榜](https://arena.ai/leaderboard/text-to-image)、[Artificial Analysis](https://artificialanalysis.ai/image/leaderboard/text-to-image)、[Reve 2.1 发布说明](https://blog.reve.com/posts/launching-reve-2.1/)。

## 为什么用 layout，而不是长 prompt

Reve 的判断是：纯文本很难无歧义地表达“某个元素必须在左上角、占多大、与谁对齐”。传统系统常让 LLM 把短 prompt 扩写成长描述，再让渲染模型生成像素；修改一句文字可能导致全图漂移。

Reve 把中间表示改成层级化 layout。每个区域可以包含：

- 位置和尺寸；
- 局部语义描述；
- 颜色等可选属性；
- 图片参考；
- 父子区域层级与空间关系。

它类似 HTML/SVG 对页面和矢量图的作用：不是最终像素，却是人和 Agent 都能读写的结构骨架。

来源：[Reve：The Layout Bet](https://blog.reve.com/posts/the-layout-bet/)。

## 已公开的系统结构

Reve 将核心模型称为 unified Large Layout Model。它能接收任意组合的：

- 自然语言指令；
- 已有 layout；
- 输入图片。

模型从内部思考轨迹中导出 layout，然后交给渲染阶段生成最终像素。官方还披露：布局模型的数据管线使用数十亿图片，从密集人工标注启动；空间推理部分通过对开放 LLM 做继续预训练和后训练获得，并明确致谢 Qwen 团队。

这说明 layout planner 与大语言模型技术紧密相关，但不代表最后的 4K renderer 就是 Qwen 或自回归 LLM。

## 图片生成过程

### 文生图

`自然语言 → Large Layout Model 做视觉规划 → 层级化 regions/layout → 4K renderer → 最终图片`

随着 layout 中区域数量增加，模型获得更长的“视觉思考上下文”，可以描述更细的对象和空间关系。Reve 的消融实验显示，同等规模下，layout 条件比纯文本条件有更好的生成和重建结果；这些数字来自厂商自报实验，应与独立盲测分开看。

### 图片编辑

`输入图片 → 解析/建立 layout → 定位目标 region → 修改该 region 的属性或描述 → 局部重渲染 → 保留其余结构`

由于每个元素可寻址，修改标题、颜色、物体位置或局部内容时，不需要只靠重新措辞整段 prompt。Reve 2.1 API 进一步把 layout 暴露给 Agent，使 Agent 可以读、分析和直接改变图片结构。

### 原生 4K

Reve 2.1 宣称 renderer 直接生成 4K×4K、约 1600 万像素结果，不经过独立超分放大步骤。这减少了最后 upscaling 时文字、边缘或角色细节发生漂移的风险。

来源：[Reve 2.1 API](https://blog.reve.com/posts/the-reve-api/)。

## 已知结构与未知结构的边界

### 可以确认

- 使用结构化、层级化 layout 作为显式中间表示。
- 有 Large Layout Model 和像素 renderer 两个逻辑阶段。
- layout planner 使用继续预训练/后训练的开放 LLM 技术，并在数十亿图片数据管线上训练空间表示。
- 2.1 原生输出 4K，不依赖独立 upscaler。

### 尚未公开

- renderer 是 diffusion、flow matching、自回归像素/视觉 token 还是混合模型；
- layout 的完整 schema、tokenization 和约束求解算法；
- Large Layout Model 和 renderer 的参数量；
- 规划与渲染是否共享部分权重；
- “局部重渲染”在像素空间还是 latent 空间发生。

## 为什么榜单表现强

Reve 的强项与结构高度吻合：密集构图、图文排版、多语言文字、局部编辑和高分辨率细节。显式 layout 减轻了纯文本条件的歧义，并让编辑从“重新生成一张相似图”变成“改变一个可寻址元素”。

它可能不一定在所有摄影审美或自由风格任务上占优，但对海报、广告、信息图、产品排版和 Agent 自动化非常有研究价值。

## 主要资料

- [Reve：The Layout Bet](https://blog.reve.com/posts/the-layout-bet/)
- [Reve：Launching Reve 2.1](https://blog.reve.com/posts/launching-reve-2.1/)
- [Reve：The Reve API](https://blog.reve.com/posts/the-reve-api/)
