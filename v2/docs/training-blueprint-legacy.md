# LingModel V2 端到端多模态 Agent 模型训练蓝图（历史稿）

> 仅归属 V2。本文保留现有原型的历史训练设想，后续需按新版 V2 模型设计重写；不得作为 V1 训练方案。

## 1. 目标

我们要从随机初始化开始，训练一个端到端、多模态、Agent 原生的语言模型。

这个仓库的核心目标不是复刻现有大模型路线，而是系统性探索小模型能力上限：在约 100M 参数规模内，通过更高效的结构设计、训练目标、上下文机制和多模态表示，让模型尽可能接近一个可执行任务的通用 Agent。

第一阶段目标：

- 参数规模约 100M。
- 支持文本、图像、音频、视频、屏幕、文档、结构化输入。
- 原生支持图像生成，而不是只能把图像生成当成外部工具。
- 支持 1M 上下文，并把长上下文作为架构目标，而不是后期补丁。
- 支持 Agent 行为：工具调用、电脑操作、规划、记忆、自检、任务执行。
- 所有核心参数从随机初始化开始训练，不依赖已有大模型权重。
- 整个系统最终走端到端联合训练：语言 backbone、多模态 encoder、图像生成 codec/decoder、Agent action head、memory/context 模块都要进入统一训练闭环。
- 能在本地或低成本环境中高频迭代。

本文档暂时不讨论具体数据来源，只规划训练这个模型前后所有需要准备的东西：模型结构、tokenizer、多模态接口、1M context、预训练、SFT、后训练、评估、推理 runtime、训练基础设施和风险决策。

## 2. 核心原则

100M 模型不应该一开始追求“大而全”的世界知识。它更适合作为能力上限探索模型：用更少参数证明多模态输入、图像生成、长上下文、工具调用、Agent loop、训练配方和推理 runtime 能够在同一个端到端系统里互相增强。

端到端是最终训练形态。工程上可以分阶段 warmup tokenizer、codec、backbone、tool format 和 long-context 模块，但这些模块不能长期变成互相隔离的外接系统。最终至少要有一轮联合训练，让跨模态理解、跨模态生成、工具行动、记忆和最终回答共享梯度信号。

模型应使用统一序列接口。文本、图片特征、音频特征、视频帧、屏幕观测、工具调用、工具结果、记忆读写、任务状态，都应该进入同一个自回归序列中。

1M 上下文必须在架构上解决。不能依赖普通全量 quadratic attention。需要局部注意力、压缩记忆、segment summary、位置外推、上下文打包策略，以及专门的长上下文训练任务。

Agent 能力不能只靠 prompt。模型需要在训练中学会什么时候直接回答、什么时候调用工具、怎么读取工具结果、怎么恢复失败、怎么判断任务完成。

参数效率优先于沿用惯例。如果传统 Transformer、传统 VLM adapter、传统 diffusion pipeline 对 100M 模型不够高效，就应该优先重设结构，而不是为了兼容常见设计牺牲小模型上限。

## 3. 模型结构

### 3.1 主体架构

建议第一版采用 decoder-only Transformer，因为它最适合统一表达：

- 用户输入
- 多模态观测
- assistant 输出
- tool call
- tool result
- 后续推理和最终回答

推荐结构：

- causal decoder-only Transformer
- GQA，减少 KV cache 成本
- SwiGLU FFN
- RMSNorm
- RoPE 或其他可扩展位置编码
- 大多数层使用 sliding-window attention
- 少数层支持全局 token 或 memory token
- 可选 recurrent compressed memory

为了探索小模型上限，主干结构可以比标准 LLM 更激进。候选优化方向：

- shared recurrent blocks：多次复用同一组 block，用时间换参数。
- multi-scale latent workspace：先把长上下文、多模态输入压到少量 latent workspace，再由主干反复读写。
- modality-specific lightweight heads：输入/输出 head 分模态，核心 reasoning trunk 共享。
- adaptive compute：简单 token 少算，复杂 token 多经过几轮 refinement。
- local-global 分层 attention：普通 token 只看局部，少量 state/memory token 负责全局通信。
- structured state tokens：让计划、工具状态、记忆摘要、图像布局成为显式状态，而不是全塞进自然语言。

初始规格建议：

| 模块 | 建议范围 |
| --- | --- |
| 总参数 | 80M-130M |
| 层数 | 12-18 |
| hidden size | 768-1024 |
| attention heads | 8-16 |
| KV heads | 2-4 |
| FFN multiplier | 2.5x-3.5x |
| 词表 | 32K-64K 文本 token，加 reserved token |
| 训练 context | 从 4K 分阶段扩到 1M |

100M 参数预算里要给多模态 adapter 留空间。更现实的做法是语言 backbone 占 80M-95M，其余给图像、音频、视频、屏幕和 document projector。

如果采用更激进的参数共享结构，可以把“参数量”和“计算深度”解耦：例如 60M-80M 共享 trunk 加多轮 recurrent refinement，可能比一次性堆到 100M 非共享层更适合探索小模型上限。

### 3.2 一个可行的 v0 参数草案

候选 v0：

- 16 层
- hidden size 768
- 12 query heads
- 4 KV heads
- FFN size 约 2048
- vocab size 48K
- input/output embedding tied
- modality adapters 控制在 10M 以内

这个配置大概率在 100M 量级附近，具体取决于 FFN、词表和 adapter 的实现。

### 3.3 为什么第一版不做 encoder-decoder

encoder-decoder 对多模态输入很自然，但会让 Agent 轨迹和工具调用更复杂。我们需要的序列经常是：

- user message
- multimodal observation
- model action
- tool result
- model continuation
- final answer

decoder-only 可以把这些事件全部放到一个 causal stream 里，更利于训练和推理 runtime 统一。

## 4. Tokenizer 和统一序列格式

### 4.1 文本 tokenizer

训练正式模型前必须先冻结 tokenizer。

要求：

- 覆盖中文和英文。
- 对代码友好。
- 对 JSON、XML-like tag、路径、URL、数字、工具 schema 友好。
- 预留多模态和 Agent 特殊 token。
- 版本稳定，可复现。

建议：

- SentencePiece unigram 或 BPE。
- 32K 更紧凑，48K 对中英文和代码更舒服。
- 至少预留 1K special tokens。

特殊 token 族：

- role token：user、assistant、system、tool、observation。
- modality token：image start/end、audio start/end、video start/end、screen start/end。
- generation token：image generation start/end、image latent row/patch、image decode config。
- agent action token：tool call start/end、arguments start/end、result start/end。
- memory token：memory read、memory write、memory update、memory confidence。
- document token：page、region、table、cell、paragraph、code block。
- time/environment token。
- error/recovery token。

### 4.2 Agent 序列格式

所有训练样本使用一个 canonical serialization。

示例：

```text
<|user|>
...
<|assistant_action|>
<|tool_call|>{"name":"...", "arguments":{...}}<|end_tool_call|>
<|tool_result|>
...
<|assistant|>
...
```

工具调用必须是严格结构化输出。模型要学会：

- 何时直接回答。
- 何时请求澄清。
- 何时调用工具。
- 如何读取工具结果。
- 工具失败后如何恢复。
- 什么时候结束任务。

### 4.3 多模态 token 接口

每种模态都需要被转成 token-like embedding，并投影到语言模型 hidden size。

100M 模型不适合一开始放很大的 encoder。第一版应该使用小而可训的 encoder：

- 图像：小 ViT 或 ConvNeXt-style patch encoder，加 projector。
- 音频：log-mel patch encoder，加 projector。
- 视频：frame sampler，共享图像 encoder，加 temporal adapter。
- 屏幕：图像 encoder，加 OCR/layout token。
- 文档：文本 token，加 layout/region embedding。

序列里要保留模态边界和元数据，但不能只靠文字 caption。模型应该直接看到可学习的视觉、音频、视频 embedding。

## 5. 多模态架构

### 5.1 图像输入

最小可行方案：

- 图片 resize 或 tile 成 patch。
- 小视觉 encoder 从随机初始化训练。
- projector 映射到 LLM hidden size。
- image tokens 插入 causal sequence。

需要决策：

- patch size。
- 每张图最多多少 image tokens。
- 高分辨率截图如何切 tile。
- 是否使用 2D position embedding。
- 图像 token 在 projection 前是否允许双向 attention。

对 Agent 来说，截图和文档图片比普通分类图片更重要，因此 layout、文字和区域关系要优先考虑。

### 5.2 音频输入

音频先转成 log-mel spectrogram patch。

需要决策：

- sample rate。
- spectrogram window 和 hop。
- patch size。
- 单段最长时长。
- speech/non-speech segmentation。
- 模型是否同时预测 transcript 和 semantic audio label。

第一阶段音频可以先聚焦 speech 和事件标签，不必一上来覆盖所有开放音频理解。

### 5.3 视频输入

视频先用稀疏采样帧和时间 token 表示。

需要决策：

- frame sampling policy。
- 固定间隔采样还是 shot-boundary 采样。
- temporal position encoding。
- motion summary token。
- 视觉细节和长时长之间的 token 预算分配。

Agent 初期更应该优先支持屏幕录制、UI 视频和操作过程，而不是开放世界视频。

### 5.4 文档和屏幕输入

Agent 模型需要理解 UI、网页、文档和文件。

需要支持：

- screenshot。
- OCR 文本。
- bounding boxes。
- table。
- document page。
- cursor/focus state。
- clickable region。
- file metadata。

屏幕和文档最好用视觉 token 加结构化 layout token 混合表达。

### 5.5 原生图像生成

图像生成不一定要用 diffusion。Diffusion 的优势是高保真和成熟，但它不是唯一方案，也不一定最适合 100M 级别、强调参数效率的 Agent 模型。

可选路线：

- latent diffusion：质量上限高，但通常需要额外 U-Net/DiT denoiser、scheduler、VAE，整体系统更重。
- autoregressive image token：把图片压成离散 token，由同一个 Transformer 像生成文字一样生成图片 token，统一性最好。
- masked image token generation：类似 masked language modeling，迭代填充图片 token，速度和全局一致性可能更好，但和 causal Agent stream 不完全同构。
- latent flow / consistency model：在连续 latent 上少步生成，可能比 diffusion 更快，但训练和稳定性需要额外研究。
- hybrid：Agent backbone 先生成低分辨率布局或 latent plan，再由小 decoder/refiner 补细节。

对 LingModel v0，推荐采用“统一 Agent backbone + 离散视觉 latent codec + 自回归图像 token head”的设计：

- 训练一个小型 image tokenizer，把图片压缩成离散 latent token。
- Agent backbone 既能读 image tokens，也能生成 image tokens。
- 生成时输出 `<|image_gen_start|>`、尺寸/风格/布局配置、latent token 序列、`<|image_gen_end|>`。
- 一个轻量 image decoder 把 latent token 还原成像素。
- 图像理解路径和图像生成路径可以共享部分底层表示，但最好解耦 projection/head，避免理解和生成互相拉扯。

这里的 image tokenizer / decoder 不应该永远当成冻结外设。更符合本项目目标的做法是：

- 先单独 warmup codec，保证基本重建能力。
- 再把 codec、Agent backbone、image generation head 放进联合训练。
- 允许 codec 的 codebook、projector、decoder 在端到端阶段继续更新。
- 如果离散 token 的 straight-through 训练不稳定，可以先冻结 codebook，只联合训练 projector/head/decoder，稳定后再解冻。

推荐的图像生成序列：

```text
<|user|>
画一张 512x512 的机器人正在读书的图片
<|assistant_action|>
<|image_gen_start|>{"width":512,"height":512,"codec":"ling-vq-v0"}<|image_latents|>
... discrete visual tokens ...
<|image_gen_end|>
```

为什么这样更适合小模型：

- 训练目标和语言模型一致，都是 next-token prediction。
- 不需要额外维护一整套 diffusion sampling runtime。
- 图像生成可以自然插入 Agent 对话、工具调用、文档生成和多模态输出中。
- 可以复用 LLM serving 的 KV cache、batching、streaming 和 tokenizer 工程。
- 小模型可以先学低分辨率、结构清晰的图片，再逐步加入 refiner。

核心挑战：

- image tokenizer 的重建质量决定生成上限。
- 图片 token 序列会很长，需要 2D-aware attention 或 row-wise cache 策略。
- 自回归生成高分辨率图片会慢。
- 纯 AR token 可能在局部纹理上不如 diffusion。
- 100M 模型的图像美学能力有限，需要从图标、UI、简单插画、低分辨率图片开始。

可优化方向：

- residual vector quantization，减少单 token 信息压力。
- semantic token 加 visual token 双通道，先生成布局语义，再生成视觉 latent。
- row-wise / block-wise generation，减少图像 token KV cache。
- coarse-to-fine decoder，先生成 128 或 256，再用小 refiner 到 512。
- editing-first 训练，让模型先学局部修改，再学完全从文本生成。

一个更大胆的结构方向是把图像生成拆成三层：

- semantic plan tokens：物体、关系、布局、风格、相机、颜色。
- coarse visual tokens：低分辨率离散 latent，保证整体构图。
- detail/refine tokens：局部 patch 或超分 token，逐步补细节。

这样模型不必一次性直接生成所有像素细节，参数利用率更高，也更接近 Agent 的工作方式：先规划，再落图，再修正。

## 6. 1M Context 策略

### 6.1 基本约束

100M 模型无法现实地对 1M token 做全量 dense attention。必须使用分层上下文机制。

### 6.2 Context 训练阶段

建议分阶段扩展：

| 阶段 | Context |
| --- | --- |
| S0 | 2K-4K |
| S1 | 8K |
| S2 | 32K |
| S3 | 128K |
| S4 | 256K |
| S5 | 1M |

每个阶段都要有验证任务，不能只看 loss 下降就进入下一阶段。

### 6.3 Attention 形态

推荐混合方案：

- 每层都有 local sliding-window attention。
- 周期性加入 global token。
- 部分层支持 long-range memory attention。
- 每个 segment 生成 compressed summary。
- 后续 segment 可以 attend 到有限数量的 compressed memories。
- 使用 sink tokens 提升长序列稳定性。

候选方式：

- 大部分层只看最近 4K-16K token。
- 每隔 N 层看 global summary tokens。
- 每个 segment 输出 memory tokens。
- 远距离信息通过 memory token 和 retrieval-like mechanism 传递。

### 6.4 位置编码

需要评估：

- RoPE scaling。
- YaRN-style extrapolation。
- ALiBi-like bias。
- learned segment position 加 local token position。

1M context 不能只依赖绝对 token 位置。更稳的做法是 local position 加 segment-level position。

### 6.5 Context packing policy

推理时 1M context 如何组成必须提前定义并训练。

可能包含：

- 最近对话。
- 文件内容。
- 工具日志。
- 记忆摘要。
- 截图。
- 检索片段。
- 当前任务状态。
- system/developer instructions。
- action history。

这套 packing policy 应该进入训练样本，让模型习惯真实 runtime 的上下文布局。

## 7. Agent 原生能力

### 7.1 工具调用

模型应该直接生成结构化 tool call。

需要准备：

- tool schema serialization。
- arguments validation。
- tool result ingestion。
- tool failure recovery。
- multi-step tool plan。
- parallel tool call 表达。
- tool availability conditioning。

模型要分清：

- 直接回答。
- 追问用户。
- 调用工具。
- 检查结果。
- 继续执行。
- 完成任务。

### 7.2 电脑和 UI 控制

桌面和网页 Agent 需要 action space：

- click。
- type。
- key press。
- scroll。
- drag。
- file operation。
- wait。
- screenshot observation。

action 表达需要结构化，并且能处理坐标、区域、焦点和当前 UI 状态。

### 7.3 规划和状态

不要把 hidden chain-of-thought 当成产品接口。更建议训练简洁的外部状态：

- task checklist。
- next action。
- blockers。
- confidence。
- completion status。
- files touched。
- tests run。

这些状态可用于 runtime 展示、任务恢复和训练监督。

### 7.4 记忆

记忆要显式建模：

- sequence 内的短期上下文。
- compressed working memory tokens。
- 模型外部的长期 memory records。
- memory read/write action。

模型必须学会：memory 是证据，但 live context 和实际工具结果优先级更高。

## 8. 总训练路线

训练分三大阶段，但最终要回到端到端联合训练：

- 预训练：学习语言、多模态、长上下文、结构化序列和基础 Agent pattern。
- SFT：学习指令跟随、工具调用、观察结果处理和任务完成格式。
- 后训练：提升可靠性、安全性、偏好、任务完成率和部署表现。

另外在正式 100M 训练前，应该先做 20M 和 50M 的小模型验证，避免一次性大训练才发现基础设计错误。

分阶段训练的目的只是降低不稳定性，不是把系统拆成多个永远分离的模型。每个阶段完成后，都应该设计一个 joint tuning 阶段，把已 warmup 的模块重新放到统一 loss 下对齐。

## 9. 预训练怎么做

预训练负责让模型获得基础分布：语言、代码、结构化格式、多模态对齐、长上下文能力、基础工具轨迹。因为全部参数从随机初始化开始，预训练必须分阶段。

预训练也要服务端到端目标。早期可以 text-only 或 codec-only warmup，但中后期必须加入跨模块联合目标，让语言 token、视觉 latent、工具 action、memory token 和最终回答在一个序列里共同优化。

### 9.1 预训练目标

预训练后的 base model 应该能：

- 生成基本连贯的中文和英文。
- 理解代码和结构化格式。
- 复制、转换、补全 JSON-like 结构。
- 接收图像、屏幕、文档等基础多模态 token。
- 建立视觉、音频 token 和文本 token 的对应关系。
- 使用超过短窗口的上下文。
- 继续简单 tool-observation 序列。
- 在长序列训练下保持稳定。

它还不需要是一个很好用的助手。助手行为主要交给 SFT 和后训练。

### 9.2 预训练阶段

建议路线：

| 阶段 | 重点 | Context | 模态 |
| --- | --- | --- | --- |
| PT-0 | 20M smoke model | 2K-4K | text only |
| PT-1 | 50M language/code base | 4K-8K | text only |
| PT-2 | 100M language/code base | 8K-32K | text only |
| PT-3 | structured sequences | 8K-32K | text + tool/schema tokens |
| PT-4 | image/screen alignment | 8K-64K | text + image + screen |
| PT-5 | image generation codec/alignment | 8K-64K | text + image input/output tokens |
| PT-6 | document/audio/video alignment | 32K-128K | expanded modalities |
| PT-7 | end-to-end joint multimodal-agent tuning | 32K-128K | text + image + screen + tools + memory |
| PT-8 | long-context continuation | 128K-1M | selected modalities |

不要直接跳到 1M context。先证明 32K、128K 下模型真的会用长上下文。

### 9.3 预训练目标函数

主目标：

- unified sequence 上的 causal next-token prediction。

端到端联合目标：

- 文本 token、工具 token、memory token、image latent token 共用统一序列 loss。
- 多模态 encoder/projector 接收来自语言任务、grounding 任务和生成任务的联合梯度。
- 图像 decoder 不只做重建，还要从 text-to-image、image editing、screen reconstruction 中接收反馈。
- Agent action head 不只学格式，还要和工具结果后的最终任务成功信号对齐。

辅助目标可以包括：

- image-text contrastive alignment。
- audio-text alignment。
- document/layout masked span recovery。
- tool-call validity loss。
- coordinate grounding loss。
- segment summary reconstruction。
- memory read/write correctness。
- long-context retrieval loss。
- completion-state classification。

辅助 loss 要模块化，方便单独开关。

### 9.4 预训练 mixture

虽然暂不讨论具体数据来源，但要提前定义训练 mixture 类型：

- 普通文本 continuation。
- 代码 continuation。
- JSON/XML/YAML 结构化 continuation。
- table 和 document serialization。
- synthetic tool traces。
- image caption/QA 序列。
- image reconstruction / image latent continuation 序列。
- text-to-image latent generation 序列。
- image editing 序列。
- OCR/layout 序列。
- audio transcription/event 序列。
- video temporal QA 序列。
- long-context retrieval 序列。
- repeated-reference consistency 任务。
- compressed-memory reconstruction 任务。

即使在预训练期，也应该少量混入结构化 Agent 轨迹，让 tool call 和 observation 成为模型原生格式，而不是 SFT 后硬塞进去的东西。

### 9.5 从随机初始化做多模态预训练

因为不用现成视觉或音频 encoder，需要特别注意 warmup。

建议：

- 先训练 text-only backbone 到稳定。
- 再引入 image/screen encoder，并使用较小学习率。
- 先做简单 alignment，再做复杂 reasoning。
- 图像稳定后加入 document layout。
- audio 先从 speech-oriented 任务开始。
- video 在 image/screen 稳定后加入。

多模态训练不能只靠 caption。模型要直接学习 modality embedding。

warmup 之后要做 joint unfreeze：

- 解冻 modality projector，让文本任务和视觉任务共同塑形表示空间。
- 解冻 image generation head，让理解和生成共享高层语义。
- 对 encoder/decoder 使用较小学习率，防止破坏已学重建能力。
- 通过 replay text-only batch 防止语言能力在多模态阶段回退。

### 9.6 长上下文预训练

长上下文预训练要同时验证架构和语义能力。

需要任务：

- controlled-distance retrieval。
- multi-needle retrieval。
- long document continuation。
- repository-style file reference。
- long tool log。
- earlier instruction retention。
- conflict resolution。
- segment summary prediction。
- memory token reconstruction。

每个 context 阶段的通过条件：

- loss 稳定。
- retrieval accuracy 达标。
- recent-token 能力不回退。
- 显存和 KV cache 可控。
- prefill 速度可接受。
- 生成不出现明显重复坍塌。

### 9.7 预训练 checkpoint

checkpoint 应按能力阶段命名，而不只是按 step。

至少保存：

- tokenizer-locked baseline。
- first stable text-only model。
- first structured-format model。
- first image/screen model。
- first image-generation-token model。
- first 32K model。
- first 128K model。
- first 1M-capable experimental model。

每个 checkpoint 包含：

- model config。
- tokenizer version。
- special token map。
- training mixture manifest。
- context length。
- optimizer state。
- eval report。
- known failure notes。

## 10. SFT 怎么做

SFT 把 base model 训练成 instruction-following agent。重点是让模型学会响应用户、调用工具、处理观察结果、管理任务状态和完成任务。

### 10.1 SFT 目标

SFT 后模型应该学会：

- 理解用户意图。
- 按用户语言和风格回答。
- 生成合法 tool call。
- 读取 tool result 后再继续。
- 只在必要时追问。
- 维护任务状态。
- 处理文件和长上下文。
- 处理多模态输入。
- 不假装完成任务。
- 行动后给出简洁 final answer。

### 10.2 SFT 序列格式

继续使用预训练里锁定的 canonical format：

```text
<|user|>
...
<|assistant_action|>
<|tool_call|>{"name":"...", "arguments":{...}}<|end_tool_call|>
<|tool_result|>
...
<|assistant_action|>
...
<|assistant|>
...
```

SFT 样本必须既有成功路径，也有失败恢复路径。真实 Agent 环境里工具经常失败、结果经常不完整，模型需要学会继续诊断。

### 10.3 SFT 能力桶

需要准备这些类型：

- direct Q&A。
- code editing。
- file inspection。
- test-running loop。
- browser/desktop action。
- multimodal QA。
- native image generation。
- image editing。
- screen understanding。
- document understanding。
- tool selection。
- tool failure recovery。
- long-context reasoning。
- memory read/write behavior。
- final answer after execution。
- refusal and permission boundary。

### 10.4 SFT mixture 策略

早期 SFT：

- 高比例 valid structured tool-call example。
- 清晰的 observation-to-continuation example。
- 简单 direct-answer example。
- 简单 multimodal instruction example。

后期 SFT：

- 模糊用户请求。
- partial failure。
- conflicting context。
- long file context。
- 多工具选择。
- 延迟 final answer。
- 多步桌面/浏览器任务。

要避免模型学成“什么都调用工具”。必须保留足够直接回答样本。

### 10.5 SFT 验证

要跟踪：

- instruction following。
- JSON/tool schema 合法率。
- tool selection accuracy。
- unnecessary tool-call rate。
- missed tool-call rate。
- failed observation 后的恢复能力。
- final answer truthfulness。
- multimodal grounding。
- image generation validity。
- image reconstruction quality。
- text-image alignment。
- long-context reference accuracy。
- language/style adherence。

只有当模型能稳定输出可解析 action 时，才适合进入后训练。

## 11. 后训练怎么做

后训练在 SFT 之后提升行为质量，包括偏好优化、reward model、RL、安全调优、工具纪律和部署体验。

### 11.1 后训练目标

后训练要提升：

- helpfulness。
- 指令精确度。
- refusal boundary。
- concise communication。
- tool-use judgment。
- long-horizon task completion。
- mistake recovery。
- completion honesty。
- prompt injection robustness。
- multimodal grounding confidence。
- image generation controllability。

### 11.2 偏好优化

先做 preference optimization，再考虑重 RL。

候选方法：

- DPO。
- IPO。
- KTO。
- ORPO。

偏好对比应覆盖：

- 合法 tool call vs 非法 tool call。
- grounded answer vs hallucinated answer。
- 简洁 final response vs 冗长噪声。
- 必要追问 vs 乱猜。
- 使用 live evidence vs 依赖过期 memory。
- 从工具错误恢复 vs 忽略错误。
- 尊重权限边界 vs 不安全行动。

对 100M 模型来说，简单偏好优化可能比复杂 RL 更稳定。

### 11.3 Reward / Judge

可以先用小 classifier 或 rule-based judge，不必一开始就训练复杂 reward model。

维度：

- task success。
- answer correctness。
- schema validity。
- tool necessity。
- observation use。
- multimodal grounding。
- safety compliance。
- final answer honesty。
- latency/cost discipline。

这些 judge 也可以成为训练和评估的统一基础设施。

### 11.4 Reinforcement Learning

RL 应该在 SFT 和偏好优化稳定后再做。

候选环境：

- tool-call sandbox。
- code edit/test loop。
- browser mini-task。
- desktop UI mini-task。
- document QA with hidden answer。
- long-context retrieval game。
- multimodal grounding task。
- image generation/editing verifier。

奖励：

- 任务完成。
- action format 合法。
- 不做多余动作。
- 观察结果后回答正确。
- 不做危险操作。
- 不提前宣布完成。
- 测试或 verifier 通过。

第一版 RL horizon 要短。长程 Agent RL 很容易成本高、噪声大。

### 11.5 安全调优

Agent 安全主要是行动安全，不只是文本安全。

需要覆盖：

- destructive action。
- credential/private data handling。
- 文档和网页里的 prompt injection。
- tool permission escalation。
- uncertainty reporting。
- refusal style。
- safe alternatives。

安全样本必须和工具调用、文件操作、浏览器操作结合。

### 11.6 部署调优

部署前要调：

- quantized inference。
- streaming behavior。
- concise final summary。
- local latency。
- context packing compatibility。
- tool parser compatibility。
- modality unavailable 时的 fallback。

runtime 合约大改后，后训练也要重新跑一轮，因为模型学到的是 runtime 暴露出来的行为格式。

### 11.7 后训练验证

不能只看聊天 benchmark。

要验证：

- real tool-loop success rate。
- parse error rate。
- task completion rate。
- safety violation rate。
- user interruption handling。
- multimodal grounding accuracy。
- image generation alignment and reconstruction quality。
- long-context retrieval。
- base language ability 是否回退。
- 部署设置下的 latency 和 memory。

## 12. 评估体系

### 12.1 语言能力

- 按 domain 的 perplexity。
- 中文/英文 instruction following。
- 代码语法和小编程任务。
- JSON validity。
- tool schema validity。

### 12.2 多模态能力

- image QA。
- text-to-image generation。
- image editing。
- image reconstruction。
- OCR QA。
- chart/table understanding。
- document page QA。
- audio transcription。
- audio event recognition。
- video temporal QA。
- screen element grounding。

### 12.3 长上下文能力

- 每个 context 阶段的 needle-in-haystack。
- multi-needle retrieval。
- long document QA。
- long codebase reference。
- tool-log summarization。
- earlier instruction retention。
- 新旧上下文冲突处理。

### 12.4 Agent 能力

- tool selection。
- valid arguments。
- failed tool recovery。
- task completion honesty。
- multi-step planning。
- browser/desktop success。
- file edit and test loop success。
- final answer 是否基于实际执行结果。

### 12.5 系统指标

- tokens per second。
- 不同 context length 下的显存。
- KV cache size。
- prefill latency。
- decode latency。
- modality encoder latency。
- quantization quality。
- local-device deployability。

## 13. 训练基础设施

需要准备：

- distributed training framework。
- mixed precision。
- activation checkpointing。
- gradient accumulation。
- sequence packing。
- resumable checkpoints。
- experiment tracking。
- dataset version manifest。
- tokenizer version manifest。
- deterministic config snapshot。
- evaluation harness。
- artifact registry。
- failure triage dashboard。
- end-to-end gradient/activation inspection。
- per-module loss and gradient norm dashboard。
- ablation runner，用于比较结构设计而不是只比较数据配方。

候选技术栈：

- PyTorch。
- FSDP 或 DeepSpeed。
- FlashAttention-compatible kernels。
- 必要时自定义 long-context attention kernels。
- WebDataset 或 streaming dataset format。
- Hydra/OmegaConf 或简单 typed config。
- Weights & Biases、MLflow 或本地替代。

## 14. 推理 Runtime

模型架构必须配套 runtime。

需要：

- tokenizer runtime。
- multimodal preprocessing runtime。
- context packer。
- KV cache manager。
- long-context compressed memory manager。
- tool-call parser。
- schema validator。
- action executor interface。
- safety filters。
- quantization path。
- batch/streaming decode。

1M context 推理还需要：

- chunked prefill。
- paged KV cache。
- compressed memory reuse。
- partial context eviction。
- segment summaries。
- modality token caching。

## 15. 安全和可靠性

需要在格式和训练层面准备：

- 工具权限边界。
- 破坏性操作确认。
- private data handling。
- prompt injection resistance。
- context-source attribution。
- refusal behavior。
- hallucination checks。
- task completion honesty。
- sandbox awareness。
- uncertainty reporting。

Agent 安全的核心是行动。模型必须学会工具结果和环境状态比猜测更可靠。

## 16. 主要风险

本项目的风险不应只被动接受，而要转化成结构和训练方法上的探索问题。

风险：

- 100M 参数可能不足以支撑强开放多模态推理。
- 1M context 可能超过小模型有效利用能力。
- 所有 modality encoder 从随机初始化训练，数据和算力需求可能高于预期。
- long-context attention 可能成为主要瓶颈。
- Agent 行为可能过拟合 serialization，而不是真正会决策。
- modality encoder 可能破坏语言模型稳定性。
- retrieval 评估好看，但真实任务表现差。
- 端到端联合训练可能出现某个模态或任务主导梯度，导致其他能力退化。

结构优化方向：

- recurrent/shared-block Transformer，用更多计算步换更少参数。
- latent workspace，把长上下文和多模态输入压成可反复读写的小状态。
- hierarchical image tokens，先语义/布局，再 coarse latent，再 detail token。
- sparse/local/global attention 混合，避免把参数和算力浪费在所有 token 两两交互。
- multi-head output，但共享 reasoning trunk，让文字、工具、图像生成共享高层能力。
- 训练时加入 routing/dropout，让模型不要依赖单一模态或单一路径。

训练优化方向：

- 先做 20M 和 50M smoke model，用于快速淘汰错误结构。
- 早期锁定 serialization，但允许模型结构快速 ablation。
- 每个 context stage 都验证通过再扩展。
- 每个 warmup 阶段后都做 joint tuning，避免模块割裂。
- 使用 loss balancing 和 gradient norm monitoring，防止端到端训练中某个任务压制其他任务。
- 把架构测试和数据质量测试分开。
- 建小型 synthetic agent environment。
- modality adapter 保持可替换，但最终纳入联合训练。
- 从第一天跟踪 tool validity、completion honesty、image generation validity 和 long-context usefulness。

衡量“小模型上限”的核心指标不是单项 benchmark，而是参数效率曲线：

- 同等参数下，能力是否更强。
- 同等能力下，参数和推理成本是否更低。
- 加入新模态后，旧能力是否保持。
- context 扩大后，模型是否真的使用远距离信息。
- 图像生成、工具调用、长上下文是否能在同一模型里互相促进。

## 17. 第一批工程里程碑

建议仓库先落这些东西：

- model config schema。
- tokenizer training script 和 reserved token map。
- minimal decoder-only Transformer。
- synthetic sequence generator。
- text-only smoke training loop。
- end-to-end joint training loop。
- checkpoint save/load。
- evaluation harness。
- tool-call parser and validator。
- image-token adapter prototype。
- image tokenizer / codec prototype。
- image generation token head。
- image decoder prototype。
- long-context attention prototype。
- recurrent/shared-block backbone prototype。
- latent workspace prototype。
- loss balancing and gradient monitor。
- 20M、50M、100M config presets。
- inference CLI。
- sequence format documentation。

## 18. 需要尽早决策的问题

- language core 和 modality adapters 的参数预算。
- 是否采用 shared-block / recurrent depth 来提高参数效率。
- 是否引入 latent workspace 作为小模型的核心工作记忆。
- tokenizer size。
- 第一批支持哪些模态。
- 图像生成采用 AR 离散 token、masked token、latent flow 还是 diffusion。
- 图像理解和图像生成是否解耦视觉 encoder/projector。
- image tokenizer 的压缩率、codebook size 和目标分辨率。
- video 是否 v0 就做一等公民，还是 image/screen 稳定后再上。
- long-context attention 机制。
- 训练框架。
- checkpoint format。
- eval suite。
- 目标部署硬件。
- 优先本地 desktop agent 还是 server inference。

## 19. 推荐 v0 路线

实际 v0 建议：

- decoder-only Transformer。
- 总参数约 100M。
- 以探索小模型能力上限为目标，优先尝试参数共享、latent workspace、分层图像 token 和端到端联合训练。
- text + image/screen 先做。
- 原生图像生成采用离散 latent token 路线，先支持低分辨率生成和简单编辑。
- audio/video 先在格式上预留，等 text/image 稳定后训练。
- long context 采用 local attention + compressed memory。
- 先做到 4K-32K context 稳定，再扩到 128K 和 1M。
- 从第一天就加入 Agent tool-call format。
- 每个模块可以 warmup，但最终必须进入统一端到端训练。
- 先训练 20M、50M pilot，再做完整 100M。

这条路线的好处是每个阶段都有可运行模型和可衡量失败报告，不需要等一次巨大训练结束才知道基础设计哪里坏了。
