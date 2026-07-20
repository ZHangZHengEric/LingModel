# Cosmos3-Super-Text2Image：结构与图片生成方式

更新日期：2026-07-20

## 一句话判断

Cosmos3-Super-Text2Image 是 64B 开放权重的 omnimodal world model 分支，核心是 Mixture-of-Transformers：自回归 Transformer 负责语言理解与推理，Diffusion Transformer 负责图片、视频、音频和动作等连续模态的迭代去噪。它的优势是结构、权重和代码可检查，代价是模型巨大、部署成本高，并且设计重心包含 Physical AI，而不只是消费级美术创作。

## 榜单位置

- Artificial Analysis 文生图综合榜第 9。
- 在同一榜单的开放权重模型中处于头部。

来源：[Artificial Analysis](https://artificialanalysis.ai/image/leaderboard/text-to-image)、[NVIDIA Cosmos 3 项目页](https://research.nvidia.com/labs/cosmos-lab/cosmos3/)。

## 模型家族

Cosmos 3 用同一基础架构覆盖：

- Cosmos3-Nano：16B；
- Cosmos3-Super：64B；
- Cosmos3-Super-Text2Image：64B；
- Cosmos3-Super-Image2Video：64B；
- Cosmos3-Nano-Policy-DROID：16B 机器人策略模型。

Text2Image 不是孤立的传统绘图模型，而是通用世界模型经过图片生成后训练得到的专门版本。

来源：[官方 GitHub](https://github.com/NVIDIA/cosmos)、[官方模型卡](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image)。

## 核心结构：Mixture-of-Transformers

Cosmos 3 由两个互补 Transformer 专家组成：

1. **Autoregressive Transformer（AR）**：处理离散 token，使用 causal self-attention 和 next-token prediction，适合语言理解、规划和世界推理。
2. **Diffusion Transformer（DM）**：处理带噪的连续多模态 token，使用 full attention，通过迭代去噪生成图片、视频、音频或动作。

两个模式共享统一 Transformer 设计、多模态 attention 层，以及编码空间和时间结构的 3D multi-dimensional RoPE（mRoPE）。这使同一基础模型既能理解世界，又能模拟或生成世界状态。

## 图片生成过程

### 基础 text-to-image

`文本 prompt → 文本 tokenizer/AR 表示 → 多模态条件序列 → 随机连续视觉 token → Diffusion Transformer 多步去噪 → VAE/视觉解码路径 → 最终图片`

官方模型文件包含 `transformer`、`vae`、`text_tokenizer`、`vision_encoder` 和 scheduler，说明它与 HiDream-O1 的直接 pixel-space 路线不同：Cosmos3 Text2Image 保留视觉编码/解码组件，并在连续视觉表示上进行扩散生成。

Generator 模式对带噪图片 token 使用 full attention，使每个空间位置能全局交互；AR 推理部分保持 causal attention，负责 prompt 语义、规划和可能的条件扩展。

### 采样过程

官方 agentic upsampling 配置给出的参考默认值包括 50 个生成步骤、guidance 4.0、flow shift 3.0。它们是官方仓库当前工具链的默认配置，不代表所有服务端部署固定使用完全相同参数。

`高斯噪声 → 第 1 次速度/噪声预测 → scheduler 更新 → … → 第 50 次更新 → 解码图片`

### Agentic upsampling

仓库还提供可选的 Agent 式增强流程：外部 reasoning model 改写 prompt，生成模型每轮产出多个候选，critic 评分后继续修正和放大。这属于部署工具链，不是 64B 基础权重本身的必需前向路径。

`prompt rewriter → 多候选生成 → critic → 选择/修正 → 再生成或上采样 → 最终图`

因此评测 Cosmos3 时应区分“裸模型一次采样”和“Agentic upsampling 完整系统”。

## 输入、输出和部署

官方仓库列出的通用生成设置包括 256p、480p、720p 分辨率档，以及 16:9、4:3、1:1、3:4、9:16 等宽高比。Hugging Face 权重约 65B 参数、BF16 文件约 133 GB；测试硬件为 H100 和 GB200。

这意味着本地可部署不等于普通消费级显卡可轻松运行。完整 BF16 权重本身就超过单张常见 GPU 显存，还需要推理激活、VAE、tokenizer 和调度器空间。官方支持 tensor parallel 和 layer-wise CPU offload，以显著增加延迟为代价降低单卡峰值显存。

## 与 HiDream-O1 的关键差别

| 对比点 | Cosmos3-Super-T2I | HiDream-O1 8B |
|---|---|---|
| 规模 | 64B | 8B |
| 定位 | Omnimodal world model | 通用图片生成基础模型 |
| 主干 | AR + Diffusion Mixture-of-Transformers | 单一 Pixel-level Unified Transformer |
| 图片空间 | 连续视觉 token，保留 VAE/视觉解码组件 | 原始像素 patch，无外部 VAE |
| 推理/生成结合 | 两类 Transformer 专家 | 同一 Transformer + 混合 attention mask |
| 典型场景 | Physical AI、世界模拟、T2I | T2I、编辑、个性化、文字和 storyboard |

## 已知限制

NVIDIA 明确提示：Cosmos3 生成内容不能视为物理准确的仿真、可靠事实推理结果或安全认证的决策依据。用于机器人、自动驾驶或科学模拟时，仍需外部验证、约束和系统级安全分析。

作为普通图片生成器，它还面临：

- 64B 部署成本高；
- 分辨率与创意工具链不一定像闭源消费产品那样便利；
- Agentic upsampling 依赖额外重写器和 critic，增加总成本；
- OpenMDW-1.1 是开放权重许可，不等同于 Apache 2.0，应单独检查使用条款。

## 研究价值

Cosmos3 是研究“语言推理 + 连续多模态扩散”如何统一到世界模型里的最好公开案例之一。它比闭源榜首更适合做结构验证、消融、微调和部署实验，也能作为 HiDream 像素级统一路线的有力对照。

## 主要资料

- [Cosmos 3 技术报告](https://arxiv.org/abs/2606.02800)
- [NVIDIA Cosmos 3 官方 GitHub](https://github.com/NVIDIA/cosmos)
- [Cosmos3-Super-Text2Image 模型卡与权重](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image)
- [Cosmos 3 项目页](https://research.nvidia.com/labs/cosmos-lab/cosmos3/)
