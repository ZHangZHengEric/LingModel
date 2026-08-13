# 头部视频生成模型：榜单、结构与训练方式

更新日期：2026-07-20

配套原理教程见 [主流视频生成技术路线](../video-generation-technical-routes/README.md)。本目录按模型家族分析当前头部系统；路线目录按 VAE、DiT、音视频联合生成、训练数据、后训练与长视频等问题拆解原理。

## 结论先行

当前视频生成已经不再只是“文字经过扩散模型变成一段无声短片”，而是同时沿五个方向发展：

1. **原生多模态音视频模型**：文字、图片、视频和音频都能作为输入，视频与声音在一次生成过程中联合产生。代表是 Gemini Omni Flash、Seedance 2.0、LTX-2 和 SkyReels V4。
2. **统一生成、参考与编辑**：文生视频、图生视频、主体参考、扩展和局部编辑被整理成同一个条件生成问题。Seedance 2.0、Gemini Omni Flash、HappyHorse、Grok Imagine 和 SkyReels V4 都在走这条产品路线。
3. **大规模潜空间 Diffusion Transformer**：视频先经时空 VAE 压缩，再由 DiT 或 MMDiT 在连续潜变量上去噪或学习流场。Sora、Wan、HunyuanVideo、LTX 与 SkyReels 的公开资料都属于这一主干路线。
4. **更长、更完整的镜头叙事**：模型开始原生学习多镜头、视频延长、首尾帧插值和跨镜头主体一致性，但真正稳定的长片仍主要依赖分镜、逐镜生成和后期拼接。
5. **后训练与推理加速**：高质量预训练之后，还会做指令微调、偏好/RLHF、质量与运动奖励优化、CFG/步数蒸馏、超分和插帧。榜单成绩测到的是整套系统，不只是基础 DiT。

## 当前榜单快照

下表采用 Arena 的 **Lab Rank**：每个实验室只保留其分数最高的模型，避免同一家族的多个清晰度或速度版本占满榜单。分数是盲选偏好 Elo；`Preliminary` 表示样本仍少、排名可能明显变化。

### 文生视频

榜单日期：2026-07-05，533,418 票。

| Lab Rank | 实验室 | 代表模型 | Elo | 备注 |
|---:|---|---|---:|---|
| 1 | Google | Gemini Omni Flash | 1527±13 | Preliminary；原生带音频 |
| 2 | ByteDance | Dreamina Seedance 2.0 720p | 1482±10 | 多模态音视频联合生成 |
| 3 | Meta | Muse Video | 1459±15 | Preliminary；尚处预览 |
| 4 | Alibaba ATH | HappyHorse 1.0 | 1430±13 | 生成、参考与编辑一体 |
| 5 | OpenAI | Sora 2 Pro | 1366±8 | 产品已于 2026-04-26 停止提供 |
| 6 | SpaceXAI | Grok Imagine Video 720p | 1352±8 | 原生音频与编辑工作流 |
| 7 | Alibaba | Wan 2.7 T2V | 1348±10 | 当前服务闭源；Wan 2.2 可研究 |

### 图生视频

榜单日期：2026-06-23，1,350,288 票。

| Lab Rank | 实验室 | 代表模型 | Elo | 备注 |
|---:|---|---|---:|---|
| 1 | ByteDance | Dreamina Seedance 2.0 720p | 1474±10 | 同时接受图片、视频和音频参考 |
| 2 | Google | Gemini Omni Flash | 1469±11 | Preliminary |
| 3 | SpaceXAI | Grok Imagine Video 1.5 Preview 720p | 1466±5 | Preliminary；专长是首帧动画化 |
| 4 | Alibaba ATH | HappyHorse 1.0 | 1444±10 | 参考主体保持与多镜头 |
| 5 | Alibaba | Wan 2.7 I2V | 1434±8 | 当前线上版本 |
| 7 | KlingAI | Kling V3 Pro | 1360±8 | 强运动与图生视频产品路线 |

### 视频编辑

榜单日期：2026-06-29，21,043 票。票数远少于生成榜，因此置信度更弱。

| Lab Rank | 实验室 | 代表模型 | Elo |
|---:|---|---|---:|
| 1 | ByteDance | Dreamina Seedance 2.0 720p | 1377±12 |
| 2 | Google | Gemini Omni Flash | 1347±16 |
| 3 | Alibaba ATH | HappyHorse 1.0 | 1308±12 |
| 4 | SpaceXAI | Grok Imagine Video | 1264±8 |
| 5 | KlingAI | Kling O3 Pro | 1251±10 |
| 6 | Runway | Gen-4 Aleph | 1194±8 |

榜单来源：

- [Arena Text-to-Video](https://arena.ai/leaderboard/text-to-video?rankBy=labs)
- [Arena Image-to-Video](https://arena.ai/leaderboard/image-to-video?rankBy=labs)
- [Arena Video Edit](https://arena.ai/leaderboard/video-edit?rankBy=labs)
- [Artificial Analysis 视频评测方法](https://artificialanalysis.ai/video/methodology)

Artificial Analysis 还把无声与带声音的 T2V、I2V、编辑拆成六个独立 Elo 池。不同池的分数不能横向相减；分辨率、时长、声音是否开启、API 是否为加速版都会改变结论。

## 本目录分析范围

### 榜单头部闭源系统

| 模型 | 为什么值得看 | 结构公开程度 | 文档 |
|---|---|---|---|
| Gemini Omni Flash | 当前 T2V 第一，生成与会话式编辑统一 | 中低 | [分析](gemini-omni-flash.md) |
| Seedance 2.0 | T2V、I2V、编辑三榜均居头部 | 中 | [分析](seedance-2.md) |
| Muse Video | 当前 T2V 第三，Meta 新媒体模型 | 低 | [分析](muse-video.md) |
| HappyHorse 1.x | 三榜前四，参考与多镜头能力强 | 低 | [分析](happyhorse-1.md) |
| Grok Imagine Video | I2V 头部，API 工作流完整 | 低 | [分析](grok-imagine-video.md) |
| Sora 2 | 仍在榜单前列，Sora 公开了时空 patch 思路 | 中低 | [分析](sora-2.md) |
| Veo 3.1 | 原生音频、素材控制和高分辨率制作链成熟 | 低 | [分析](veo-3-1.md) |

### 可深入研究的公开结构

| 模型 | 代表路线 | 开放程度 | 文档 |
|---|---|---|---|
| SkyReels V4 | 双流 MMDiT、音视频联合生成、统一编辑 | 论文公开，权重未确认开放 | [分析](skyreels-v4.md) |
| Wan 2.2 | 按噪声阶段路由的双专家视频扩散 | 代码与权重开放 | [分析](wan-2-2.md) |
| HunyuanVideo 1.5 | 8.3B DiT、3D causal VAE、稀疏注意力 | 训练代码与权重开放 | [分析](hunyuanvideo-1-5.md) |
| LTX-2 / 2.3 | 非对称双流音视频 DiT | 核心代码、权重与训练器开放 | [分析](ltx-2.md) |

## 如何读“结构已公开”

文档把证据分成四层：

- **网络级确认**：论文、模型代码或模型卡明确给出 VAE、DiT、注意力、参数量或训练目标。
- **训练级确认**：公开数据处理、预训练阶段、SFT/RLHF、蒸馏或优化器。
- **系统级确认**：只知道 API 支持什么输入输出、是否会保留场景、是否生成声音。
- **未知**：没有一手资料；不会根据效果或旧版本擅自补成“肯定使用某某架构”。

闭源系统的榜单更能回答“现在用哪个效果好”，开放模型更能回答“它究竟为什么工作、如何训练和部署”。学习时应把两类资料搭配起来。
