# 主流图片生成模型：技术路线图解

这组文档不是按厂商做产品介绍，而是按“图片究竟怎样被生成出来”拆解主流技术路线。读完后，你应该能看懂一份模型技术报告中的 VAE、U-Net、DiT、Flow Matching、视觉 Token、CFG、ControlNet、蒸馏等关键词，并能判断一个模型为什么快、为什么擅长文字、为什么容易保持人物一致性。

> 资料状态：2026 年 7 月。公开论文和官方模型卡能确认的结构会明确写出；闭源模型没有公开的部分会标为“未披露”，不会根据效果猜架构。

如果希望先从榜单头部的具体模型入手，可配合阅读 [头部模型逐一分析](../image-generation-models/README.md)；本目录负责解释这些模型背后的通用原理。

## 一张图看完整生成链路

```mermaid
flowchart LR
  A["用户意图<br/>文字、参考图、遮罩、布局"] --> B["条件理解<br/>文本编码器或多模态模型"]
  B --> C{"生成表示"}
  C -->|"像素"| D["像素空间生成"]
  C -->|"连续潜变量"| E["VAE 潜空间"]
  C -->|"离散视觉 Token"| F["视觉词表"]
  D --> G{"生成动力学"}
  E --> G
  F --> H["自回归 next-token"]
  G --> I["扩散去噪"]
  G --> J["Flow Matching / Rectified Flow"]
  H --> K["解码为像素"]
  I --> K
  J --> K
  K --> L["图片"]
  M["布局规划、搜索、代码与自检"] -.->|"可包在生成器外层"| B
  M -.->|"迭代修改"| L
```

这张图里有三个相互独立的问题：

1. **图片用什么表示**：原始像素、VAE 的连续潜变量，还是离散视觉 Token。
2. **怎样从随机状态走到图片**：逐步去噪、学习连续速度场，或像语言模型一样逐 Token 预测。
3. **生成器外面是否有规划系统**：模型可能先做布局、检索资料、写代码，再调用渲染器。这是产品系统结构，不等于底层渲染器结构。

## 阅读顺序

| 文档 | 回答的问题 |
|---|---|
| [01｜共同积木](01-common-building-blocks.md) | 文本编码器、VAE、注意力、采样器分别做什么？ |
| [02｜扩散与潜空间扩散](02-diffusion-and-latent-diffusion.md) | 为什么“加噪再去噪”能学会画图？Stable Diffusion 如何省算力？ |
| [03｜DiT 与 Flow Matching](03-dit-and-flow-matching.md) | 为什么 U-Net 被 Transformer 替代？FLUX、SD3、Qwen-Image 在走什么路线？ |
| [04｜自回归与统一多模态](04-autoregressive-and-unified-models.md) | 图片能否像文字一样逐 Token 生成？理解和生成如何放进同一个模型？ |
| [05｜像素空间统一生成](05-pixel-space-generation.md) | 为什么有模型选择绕过外置 VAE，直接处理像素块？ |
| [06｜Agent 与布局规划](06-agentic-and-layout-generation.md) | “先思考、再画图”到底改变了哪一层？ |
| [07｜控制、编辑与一致性](07-control-editing-and-consistency.md) | ControlNet、IP-Adapter、LoRA、遮罩编辑分别怎样控制结果？ |
| [08｜加速与蒸馏](08-acceleration-and-distillation.md) | 为什么有的模型 4 步就能出图？加速损失了什么？ |
| [09｜路线对比与选型](09-route-comparison.md) | 各路线优势、劣势、代表模型和适用场景如何横向比较？ |

## 先建立四个判断原则

### 1. 模型名字不等于一种架构

同一产品家族会换代。例如早期 Stable Diffusion 主要是潜空间 U-Net 扩散，Stable Diffusion 3 改为 MMDiT 与 Rectified Flow。判断架构要看具体版本。

### 2. “原生多模态”不自动等于“自回归出图”

原生多模态可以指共享语义模型、共享上下文或统一训练，也可能在最后仍调用扩散/Flow Matching 图像头。除非论文或模型卡公开，否则不能从聊天式交互推断底层生成方式。

### 3. 排名衡量的是整个系统

在线榜单通常同时受到提示词改写、推理步数、分辨率、采样器、安全策略、后处理和隐藏系统提示影响。榜单分数不是纯粹的网络架构对比。

### 4. “开源”要拆成不同层次

公开论文、开放权重、开放训练代码、开放数据配方和可商用许可证是五件不同的事。文档里的“公开结构”只表示有足够资料验证，不代表模型一定能自由商用。

## 术语速查

| 术语 | 一句话理解 |
|---|---|
| VAE | 把大图片压缩到较小潜空间，生成完成后再解码回来 |
| Latent | 图片的压缩连续表示，不是人类可直接观看的图 |
| Visual Token | 把图片离散化成有限词表中的编号 |
| U-Net | 早期扩散模型常用的多尺度卷积去噪网络 |
| DiT | 用 Transformer 做扩散或流模型的主干 |
| Cross-attention | 让图像特征在生成时读取文本或参考图条件 |
| CFG | 放大“有条件预测”和“无条件预测”的差，增强提示词服从度 |
| Flow Matching | 学习一条从噪声分布流向真实图片分布的速度场 |
| Rectified Flow | 倾向学习更直、更易积分的传输路径 |
| Distillation | 让小模型或少步模型模仿昂贵教师模型 |

## 主要资料

- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)
- [Scalable Diffusion Models with Transformers（DiT）](https://arxiv.org/abs/2212.09748)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Stable Diffusion 3 Technical Report](https://arxiv.org/abs/2403.03206)
- [Emu3: Next-Token Prediction is All You Need](https://arxiv.org/abs/2409.18869)
- [ControlNet](https://arxiv.org/abs/2302.05543)
- [Latent Consistency Models](https://arxiv.org/abs/2310.04378)
