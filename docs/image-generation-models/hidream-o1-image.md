# HiDream-O1-Image：结构与图片生成方式

更新日期：2026-07-20

## 一句话判断

HiDream-O1-Image 是本组里结构最透明、路线最激进的模型之一：它不用外部 VAE，也不用彼此分离的预训练文本编码器，而是把原始像素 patch、文本 token 和任务条件放进同一个 Pixel-level Unified Transformer，以 pixel-space flow matching 直接预测干净图片 patch。

## 版本与榜单关系

Artificial Analysis 当前头部显示的是 `HiDream-O1-Image-1.5`，其具体权重和完整技术报告尚未公开。公开论文与代码对应：

- HiDream-O1-Image：8B，完整模型，官方示例使用 50 步。
- HiDream-O1-Image-Dev：8B 蒸馏/加速变体，官方示例使用 28 步。
- HiDream-O1-Image-Dev-2604：开放权重文本生成版本。
- HiDream-O1-Image-Pro：论文验证的 200B+ 扩展版本，未作为开放权重发布。

因此本文能精确解释的是公开 O1 架构；`1.5` 与该架构的继承关系应视为同一家族线索，而不是已确认的逐层结构。

来源：[Artificial Analysis 榜单](https://artificialanalysis.ai/image/leaderboard/text-to-image)、[官方 GitHub](https://github.com/HiDream-ai/HiDream-O1-Image)、[技术报告](https://arxiv.org/abs/2605.11061)。

## 核心结构

### 1. Reasoning-Driven Prompt Agent

生成模型前面有一个基于 Gemma 的提示词 Agent。它先分析空间布局、主体属性、物理逻辑、上下文关系和图片内文字，再把用户请求改写成更明确的英文条件。

这是一个独立组件，不是图片扩散主干本身。官方仓库默认把 Agent 和图片模型分开运行。

### 2. 三类统一 token

模型把输入整理成三类 token：

1. **Text tokens**：提示词使用主干原生词表离散化；8B 主干从 Qwen3-VL-8B-Instruct 初始化。
2. **Condition tokens**：编辑原图或人物参考图由 SigLIP-2 视觉编码器映射为语义 token，再投影到共享空间。
3. **Generation tokens**：目标图片先与高斯噪声按 diffusion timestep 做线性插值，再切成不重叠的原始像素 patch 并投影。

要注意一个细节：“没有外部 VAE 或分离的文本编码器”不等于完全没有视觉编码器。参考图条件仍使用 SigLIP-2；真正被取消的是把目标图片压缩到 VAE latent 后再扩散的传统路径。

### 3. Unified Transformer

主干是 decoder-only Transformer，8B 版本继承 Qwen3-VL 的多模态预对齐。已公开组件包括：

- RMSNorm；
- SwiGLU；
- RoPE；
- timestep 作为额外特殊 token；
- 可学习的像素 patch 输入与输出 embedding。

### 4. Hybrid Unified Attention

- 文本和条件 token 使用 causal attention，只看序列中先前的多模态 token。
- 图片 generation token 使用 full attention，可以看所有 token 和所有图片位置。

这种掩码让同一 Transformer 同时保留语言模型的因果推理方式，以及 Diffusion Transformer 需要的全局空间交互。

## 图片生成过程

`原始提示词 → Gemma Prompt Agent 推理并改写 → 文本 token`

`随机像素噪声 → 切成像素 patch → generation tokens`

`文本/参考图/任务条件 token + generation tokens → Unified Transformer 全局交互 → 预测干净图片 patch → 重组为图片`

每一个扩散时间步都会重复调用 Unified Transformer。模型学习的 flow matching 目标预测从噪声到真实像素的连续方向；最终线性预测头把输出 token 映射回干净像素 patch。

训练目标还加入 LPIPS 和 perceptual DINO loss，以弥补纯像素回归对长距离语义一致性和感知质量的不足。

## 训练方式

公开报告描述了渐进式 generalist pre-training：

- 第一阶段在 512×512 上联合训练 text-to-image、language modeling 和 multimodal understanding；
- 随后提升分辨率并加入编辑、参考主体和复杂排版任务；
- 最终使用高于 2048×2048 的高质量子集做高保真细化；
- 保留原图宽高比，支持灵活多分辨率。

训练数据被组织成图片-文本对、编辑 triplet 和主体参考样本，并特别包含幻灯片、海报、文档和长文本图片。

## 与传统 latent diffusion 的差别

传统路线：

`文本 → 独立 CLIP/T5 编码器`

`图片 → VAE latent → latent DiT 去噪 → VAE 解码 → 像素`

HiDream-O1 路线：

`文本 token + 条件 token + 带噪原始像素 patch → 同一 Transformer → 干净原始像素 patch`

优点是减少 VAE 对高频细节和文字边缘的压缩损失，并缩短文本语义与像素生成之间的结构距离。代价是像素 token 数量大，尤其在 2048×2048 时对显存、注意力计算和训练数据质量要求很高。

## 研究价值与限制

这是研究统一视觉生成架构的首选案例：论文、8B 权重、推理代码、调度器和提示词 Agent 都已公开。

需要保留三点谨慎：

- 公开报告中的自报 benchmark 结果不应替代独立盲测。
- 200B+ Pro 与榜单中的 1.5 版本不是公开可复现权重。
- Prompt Agent 对最终成绩贡献很大，评估主干时应分别测试“原始提示词”和“Agent 改写提示词”。

## 主要资料

- [HiDream-O1-Image 技术报告](https://arxiv.org/abs/2605.11061)
- [HiDream-O1-Image 官方 GitHub](https://github.com/HiDream-ai/HiDream-O1-Image)
