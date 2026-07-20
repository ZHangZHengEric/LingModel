# 04｜自回归图片生成与统一多模态模型

自回归路线把图片变成离散 Token，然后像语言模型写句子一样，一个接一个预测视觉 Token。它最吸引人的地方，是文字、图片乃至视频都能被放进同一种 next-token 训练框架；它最棘手的地方，是图片 Token 数量庞大，而且一维生成顺序并不完全符合二维视觉结构。

## 1. 从“词”到“视觉词”

语言模型面对的是有限词表，图片像素却是连续值。自回归图像模型通常先训练一个视觉 Tokenizer：

1. Encoder 把图片压成网格特征。
2. Quantizer 把每个特征匹配到代码本中最近的向量。
3. 每个代码本向量有一个整数 ID，这就是视觉 Token。
4. Decoder 可以把这些 ID 还原为图片。

```mermaid
flowchart LR
  A["二维图片"] --> B["视觉 Encoder"]
  B --> C["连续特征网格"]
  C --> D["向量量化 Codebook"]
  D --> E["离散视觉 Token 网格"]
  E --> F["按规则排成序列"]
  F --> G["自回归 Transformer"]
```

代码本越小，压缩越强但细节容易损失；Token 网格越密，重建更好但生成序列更长。这是自回归路线最核心的质量—成本权衡。

## 2. Next-token 是怎样生成图片的

给定文本条件 $c$ 和已经生成的视觉 Token，模型把整幅图的概率分解为：

$$p(z_1,\ldots,z_n|c)=\prod_{i=1}^{n}p(z_i|z_{<i},c)$$

```mermaid
sequenceDiagram
  participant P as 文本提示词
  participant T as Transformer
  participant S as 已生成视觉序列
  P->>T: 文本 Token
  S->>T: BOS, z₁, z₂, ...
  T-->>S: 预测下一个 zᵢ
  Note over T,S: 采样并追加，直到 EOS 或固定长度
  S-->>S: 重排为二维 Token 网格
  S-->>S: 视觉 Decoder 解码
```

每一步都会对视觉词表输出概率分布。Temperature、top-k、top-p 等语言模型采样方法同样可以控制图片多样性。

## 3. 为什么这条路线有吸引力

### 统一训练目标

文字续写、视觉理解、文生图、视频预测都可以写成“给定前文，预测下一个 Token”。工程上可以共享 Transformer、数据管线和 Scaling Law。

### 与语言推理天然衔接

模型可以先输出文字推理 Token，再输出视觉 Token；或在文字、图片、视频之间交错预测。这给“理解—计划—生成”统一模型提供了直接路径。

### 离散概率容易解释

每一步是对有限视觉词表分类，概率建模明确，也能使用语言模型成熟的采样和上下文机制。

## 4. 为什么它没有全面取代扩散

### 串行瓶颈

传统自回归必须等上一个 Token 生成后才能生成下一个。若一张图有数千甚至数万 Token，延迟很高；扩散/Flow 每一步可并行更新整张潜变量网格。

### 错误累积

前面生成的错误会成为后续条件。模型不能像扩散那样在后期同时修正所有区域。

### 二维结构被线性化

从左到右、从上到下只是人为扫描顺序。相邻的一维 Token 未必对应语义相关区域，而图像需要全局构图和双向一致性。

### Tokenizer 上限

生成模型不可能恢复视觉 Tokenizer 已经量化丢失的信息。代码本坍缩、纹理抖动和小字损坏都会限制最终效果。

## 5. Emu3：纯 next-token 多模态路线

[Emu3](https://arxiv.org/abs/2409.18869) 把文字、图片和视频都 Token 化到离散空间，并使用单一 Transformer 做 next-token prediction。论文明确强调不依赖扩散模型或额外组合模块，是观察纯自回归多模态能力的重要样本。

```mermaid
flowchart TB
  TXT["文本"] --> TT["文本 Tokenizer"]
  IMG["图片"] --> VT["视觉 Tokenizer"]
  VID["视频"] --> VT
  TT --> U["统一 Token 序列"]
  VT --> U
  U --> TR["单一自回归 Transformer"]
  TR --> O1["文本输出"]
  TR --> O2["图片 Token 输出"]
  TR --> O3["视频 Token 输出"]
```

## 6. Janus-Pro：统一主干，但视觉编码解耦

[Janus-Pro](https://arxiv.org/abs/2501.17811) 延续 Janus 家族的统一多模态框架：理解任务和生成任务共享自回归 Transformer，但使用适合各自目标的视觉编码路径。设计动机是避免“理解需要抽象语义”和“生成需要保留细节”互相争夺同一个视觉表示。

这说明“统一”不一定意味着每一层都共享。更现实的设计常是：任务专用的输入/输出接口 + 共享的核心推理主干。

## 7. 混合路线：先自回归思考，再连续生成

自回归和扩散并非只能二选一。NVIDIA [Cosmos 3](https://arxiv.org/abs/2606.02800) 公开描述了 Mixture-of-Transformers 架构，把自回归推理与 Diffusion Transformer 生成结合起来。

```mermaid
flowchart LR
  A["用户条件"] --> B["自回归推理<br/>理解、规划、补全语义"]
  B --> C["连续多模态条件"]
  C --> D["Diffusion Transformer<br/>并行去噪生成"]
  D --> E["图片或视频"]
```

这种组合让离散自回归擅长的逻辑规划，与连续生成擅长的高维视觉合成分工协作。代价是系统和训练目标更复杂。

## 8. “原生多模态”要谨慎解读

GPT Image、Gemini 图像模型、HunyuanImage 等产品会使用“原生多模态”“统一生成编辑”等描述，但如果官方没有公开视觉 Tokenizer、生成头或训练目标，就不能断言其底层一定是纯自回归、扩散或 Flow。

可以确认的通常是能力边界：

- **GPT Image 2**：官方 API 支持生成、编辑、多轮和高保真图像输入；核心渲染网络未公开。
- **Gemini 图像模型**：官方说明支持原生多模态和思考过程中的图像；具体图像解码路径未完整公开。
- **HunyuanImage 3.0**：官方仓库称其为原生多模态架构并支持推理与提示词增强；应以其发布版技术资料为准，不从产品交互推断内部生成器。

## 9. 路线对比

| 维度 | 纯自回归视觉 Token | 扩散 / Flow |
|---|---|---|
| 基本动作 | 预测下一个离散 Token | 更新整张连续状态 |
| 并行性 | 传统生成串行 | 每个去噪步内高度并行 |
| 与 LLM 统一 | 非常自然 | 通常需多模态接口或混合主干 |
| 全局修正 | 较弱，早期错误会累积 | 可在多步中全局共同调整 |
| 表示瓶颈 | 离散视觉 Tokenizer | VAE 或像素表示 |
| 采样多样性 | Temperature / top-k / top-p | 噪声、求解器、CFG、步数 |
| 典型模型 | Emu3、Janus-Pro | SD3、FLUX、Qwen-Image |

## 资料

- [Emu3](https://arxiv.org/abs/2409.18869)
- [Janus-Pro](https://arxiv.org/abs/2501.17811)
- [Cosmos 3](https://arxiv.org/abs/2606.02800)
- [OpenAI Image Generation Guide](https://developers.openai.com/api/docs/guides/image-generation)
- [Gemini Image Model Card](https://deepmind.google/models/model-cards/gemini-3-1-flash-image/)
- [HunyuanImage 3.0 官方仓库](https://github.com/Tencent-Hunyuan/HunyuanImage-3.0)
