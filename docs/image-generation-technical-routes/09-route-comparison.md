# 09｜技术路线总对比与选型

不存在对所有任务都最优的图片生成架构。选择路线时，需要把质量拆成语义理解、构图、文字、纹理、编辑一致性，再与速度、显存、开放程度和可训练性一起比较。

## 1. 核心路线矩阵

| 路线 | 图片表示 | 生成方式 | 设计动机 | 主要优势 | 主要劣势 | 公开代表模型 |
|---|---|---|---|---|---|---|
| 像素扩散 | RGB 像素 | 多步去噪 | 避免压缩损失 | 直接优化像素、重建上限高 | 高分辨率成本极高 | 早期 Imagen 级联系统 |
| 潜空间 U-Net 扩散 | VAE 连续 Latent | 多步去噪 | 用感知压缩换算力 | 生态成熟、控制插件丰富 | VAE 与 U-Net 扩展瓶颈 | SD 1.x/2.x、SDXL |
| 潜空间 DiT + Flow | VAE 连续 Latent | 速度场 + ODE | 扩展模型并缩直生成轨迹 | 规模化、跨模态交互强 | 注意力昂贵、仍受 VAE 限制 | SD3、FLUX、Qwen-Image |
| 离散视觉 Token 自回归 | Codebook Token | Next-token | 与 LLM 统一训练目标 | 推理与多模态统一自然 | 串行慢、错误累积、量化损失 | Emu3、Janus-Pro |
| 像素 Patch + Flow/Transformer | RGB Patch | 连续速度场 | 绕过外置 VAE | 细字和精细编辑潜力高 | Token 多、训练部署昂贵 | HiDream-O1 |
| AR 推理 + Diffusion/Flow 渲染 | 离散语义 + 连续视觉 | 先规划再并行生成 | 逻辑与视觉分工 | 复杂任务和长指令更强 | 系统复杂、延迟更高 | Cosmos 3 |
| Agent / Layout 外层 | 布局、代码、工具状态 | 规划—渲染—检查循环 | 把可验证约束显式化 | 排版、事实、多轮修改强 | 多次调用、成本和不确定性高 | Reve、Muse 系统 |

## 2. 三个维度组合，而不是单选题

一个完整模型可以同时是“VAE 潜空间 + MMDiT 主干 + Flow Matching 目标 + Agent 外层”。正确的分析方法是逐层标注：

```mermaid
flowchart TB
  A["模型 / 产品"] --> B{"表示层"}
  B --> B1["像素"]
  B --> B2["连续 Latent"]
  B --> B3["离散视觉 Token"]
  A --> C{"主干层"}
  C --> C1["U-Net"]
  C --> C2["Transformer / MMDiT"]
  A --> D{"生成目标"}
  D --> D1["扩散去噪"]
  D --> D2["Flow Matching"]
  D --> D3["Next-token"]
  A --> E{"系统层"}
  E --> E1["单次生成"]
  E --> E2["布局 / Agent / 工具循环"]
```

例如：

- **SDXL**：连续 Latent + U-Net + 扩散去噪 + 通常单次生成。
- **Stable Diffusion 3**：连续 Latent + MMDiT + Rectified Flow。
- **Emu3**：离散视觉 Token + Transformer + Next-token。
- **HiDream-O1**：像素 Patch + Unified Transformer + Flow Matching。
- **Cosmos 3**：自回归推理 + Diffusion Transformer 连续生成。
- **Reve**：已知系统层有 Layout Model + Renderer；Renderer 细节未披露。

## 3. 按需求选择路线

```mermaid
flowchart TD
  A["你的首要目标是什么？"] -->|"本地可控与生态"| B["SDXL / 开放潜扩散生态"]
  A -->|"综合高质量与复杂提示"| C["DiT + Flow 家族"]
  A -->|"研究统一多模态"| D["Emu3 / Janus-Pro / Cosmos"]
  A -->|"小字、排版、精细像素"| E["像素空间或布局优先系统"]
  A -->|"实时预览"| F["少步蒸馏模型"]
  A -->|"主体与结构严格保持"| G["原生编辑 + ControlNet / Adapter / Mask"]
  A -->|"事实、图表、多轮设计"| H["Agent + 搜索 / 代码 / 自检"]
```

### 本地创作和社区微调

优先看开放权重、显存要求、LoRA/ControlNet 生态和许可证。SDXL 生态成熟；FLUX、Qwen-Image 等新 DiT/Flow 模型质量更强，但训练与部署资源通常更高。

### 中文文字和海报

不能只看“总体审美”。需要专门测试：中文字符准确率、长文本、多字号、倾斜文字、指定布局与小字。Qwen-Image、像素空间模型、Layout-first 或带 OCR 自检的 Agent 系统在设计动机上更对症，但仍应以真实任务 A/B 测试。

### 角色与商品一致性

模型路线只是底座。多参考图编码、身份 Adapter、训练数据覆盖、遮罩和多轮状态保持更关键。单次文生图排行榜无法代表一致性编辑能力。

### 实时交互

首看推理步数、单步主干大小、CFG 是否双分支、量化支持和首图延迟。4 步 9B 模型不一定比 20 步 2B 模型更快，需要在目标硬件实测。

## 4. 代表模型结构速查

| 模型 | 可确认路线 | 优势倾向 | 主要边界 |
|---|---|---|---|
| Stable Diffusion XL | VAE + U-Net 潜扩散 | 本地生态、LoRA、ControlNet | 文字与复杂指令弱于新一代 |
| Stable Diffusion 3 | VAE + MMDiT + Rectified Flow | 文本交互、可扩展性 | 大模型推理资源较高 |
| FLUX.1 / FLUX.2 | VAE + Flow Matching Transformer | 画质、提示词、多参考编辑 | 不同版本许可证与微调性不同 |
| Qwen-Image 系列 | VLM 语义编码 + VAE + MMDiT | 中英文文字、生成编辑统一 | 部署成本与具体版本差异大 |
| Emu3 | 离散视觉 Token + 单一 AR Transformer | 统一图文视频 next-token | 串行视觉生成成本 |
| Janus-Pro | 解耦视觉编码 + 共享 AR 主干 | 理解生成统一 | 生成质量受视觉 Tokenizer 限制 |
| HiDream-O1 | 像素 Patch + Unified Transformer + Flow | 文字、像素级细节、编辑 | 计算量与生态成熟度 |
| Cosmos 3 | AR 推理 + Diffusion Transformer | 世界理解、复杂多模态生成 | 混合系统复杂且资源需求高 |
| GPT Image 2 | 官方确认生成、编辑、多轮、高保真输入 | 产品完成度、指令编辑 | 核心网络未公开，不能归类 |
| Gemini 图像模型 | 原生多模态、思考与搜索 grounding | 知识、交互、编辑 | 完整图像解码路径未公开 |
| Reve | Layout Model + Renderer | 排版与可控设计 | Renderer 结构未披露 |
| Muse Image | Agentic search/coding/self-refinement | 复杂任务、工具组合 | 核心自然图像渲染器未披露 |

## 5. 读模型发布稿时要问的十个问题

1. 图片在像素、连续 Latent 还是离散 Token 中生成？
2. 是否使用 VAE？空间压缩率和重建质量怎样？
3. 主干是 U-Net、DiT、MMDiT 还是统一多模态 Transformer？
4. 目标是噪声预测、Flow Matching、Rectified Flow 还是 next-token？
5. 文本条件通过独立编码器、LLM/VLM 还是共享主干提供？
6. 推理步数是多少？是否蒸馏？CFG 是否需要双分支？
7. 编辑是原生联合训练，还是 ControlNet/Adapter/Inpainting 外接模块？
8. 排名使用了怎样的提示词改写、分辨率、采样和后处理？
9. 论文、权重、训练代码、数据配方和许可证分别开放到什么程度？
10. 厂商没有披露的层，分析者是否明确保持未知，而不是凭效果猜测？

## 6. 榜单与架构应怎样结合看

榜单适合回答“在当前评测设置中，人更喜欢哪个系统输出”；架构分析适合回答“为什么它可能擅长某类任务、成本在哪里、能否部署或微调”。两者结合时建议：

1. 先按用途筛榜单：文生图、编辑、文字、速度不是同一榜。
2. 再记录具体版本、API 日期、默认分辨率和价格。
3. 用公开资料标注结构，不公开就写未知。
4. 用自己的 20–50 条真实提示词做盲测。
5. 单独测中文、人物一致性、局部编辑、失败恢复和延迟。

最终选择通常不是“理论最先进的架构”，而是“在你的约束下，整个系统的质量—速度—成本—可控性最合适”。

## 7. 最短结论

- **目前开放高质量模型的主航道**：潜空间 + DiT/MMDiT + Flow Matching。
- **生态最成熟的经典路线**：VAE + U-Net 潜扩散。
- **统一图文推理最直接的路线**：离散视觉 Token + 自回归 Transformer。
- **绕开压缩损失的探索**：像素 Patch + Unified Transformer / Flow。
- **复杂设计任务的重要增量**：布局、检索、代码、自检构成的 Agent 外层。
- **实时生成的关键**：蒸馏、少步求解、量化与缓存，而不只是缩小模型。

## 资料入口

- [Artificial Analysis Text-to-Image Leaderboard](https://artificialanalysis.ai/image/leaderboard/text-to-image)
- [Latent Diffusion](https://arxiv.org/abs/2112.10752)
- [DiT](https://arxiv.org/abs/2212.09748)
- [Flow Matching](https://arxiv.org/abs/2210.02747)
- [Stable Diffusion 3](https://arxiv.org/abs/2403.03206)
- [Emu3](https://arxiv.org/abs/2409.18869)
- [HiDream-O1](https://arxiv.org/abs/2605.11061)
- [Cosmos 3](https://arxiv.org/abs/2606.02800)
