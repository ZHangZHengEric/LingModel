# LingModel V1 训练路线

> V1 三阶段训练代码已经实现。本路线服从 [V1 模型设计](model-design.md) 中“成熟 LLM 主干 + One-step Visual Generator + VAE Decoder”的结构；生产质量仍需使用真实数据逐阶段验收。

![LingModel V1 修正后的三阶段训练路线](assets/lingmodel-v1-corrected-three-stage-training-plan-v3.png)

**图 1｜修正后的三阶段训练路线。** Stage 2 不再冻结整个 LLM：目标视觉 hidden states、Visual Latent Head 和 One-step Generator 在同一个生成 loss 下联合形成。输入图片理解使用独立的 Semantic Image Encoder + Understanding Projector。Stage 3 从 Stage 2 checkpoint 继续做多模态指令微调，重点是学会遵循不同指令，而不是到此时才学习基础视觉 latent。

## 1. 结论先行

实际仍然只有三个主阶段，但第二、第三阶段的含义需要修正：

| 阶段 | 核心任务 | 主要数据 | 训练 | 默认冻结 | 产物 |
| --- | --- | --- | --- | --- | --- |
| Stage 1：Continuous VAE | 学会压缩和还原像素 | 高质量图片 | VAE Encoder + Decoder | 不使用 LLM | VAE checkpoint |
| Stage 2：统一多模态预训练 | 同时学会图片理解、形成目标视觉 hidden states 和一步生成 | 纯文本、图片→文字、文字→图片、少量交错图文 | 两类 projector、visual query/2D position、LLM LoRA/选定层、Visual Latent Head、One-step Generator | Semantic Image Encoder + VAE | Multimodal base checkpoint |
| Stage 3：多模态指令微调 | 在多种指令下稳定调用已有理解与生成能力 | VQA、caption、文生图、编辑、补全、多参考、纯文本指令 | 继续联合训练 Stage 2 模块，使用更低学习率 | Semantic Image Encoder + VAE | 最终 LingModel V1 |

部署路径不变：

```text
Interleaved image/text context
  -> Adapted LLM
  -> Target Visual Hidden States
  -> Visual Latent Head
  -> One-step Visual Generator（1 NFE）
  -> VAE Decoder（1 次）
  -> Image
```

模型没有 `target_geometry`、mask、knownness 或 task mode 等额外语义输入：

- 文生图只输入文字；LLM 先生成图片宽高 header，runtime 内部追加对应 visual query grid。
- 编辑和补全只输入文字与图片；输出宽高继承输入图片，LLM 仍产生统一图片 header。
- Generator 的随机状态在模块内部采样，不作为 LLM 输入。

为避免把训练标签误认为推理输入，三类信息严格分开：

| 类型 | 内容 | 是否进入 LLM |
| --- | --- | --- |
| 推理时外部语义输入 | `text`、可选 `input_images[]` | 是；图片先在内部编码为两类连续 token |
| 训练监督 | `target_text` 或完整 `target_image` | 否；只用于构造 language/generation loss |
| 模型内部状态 | 图片 header、visual query grid、Generator 随机状态 | header/query 经 LLM continuation；随机状态只在 Generator 内部 |

## 2. 两类视觉表示必须分清

### 2.1 用于理解的语义视觉 token

```text
Input Image
  -> pretrained Semantic Image Encoder
  -> Understanding Projector
  -> semantic visual tokens
  -> LLM
```

Semantic Image Encoder 可以从 SigLIP、CLIP、DINO 系模型起步。它负责对象、属性、关系、文字和场景语义。第一版冻结 encoder，完整训练 projector；如果领域差异明显，再对 encoder 最后若干层做 LoRA 或小学习率适配。

### 2.2 用于生成的精细 VAE latent

```text
Target Image
  -> frozen VAE Encoder
  -> target VAE latent grid（训练监督）

Target Visual Queries
  -> adapted LLM
  -> H_visual
  -> Visual Latent Head
  -> One-step Generator
  -> predicted VAE latent grid
```

VAE latent 负责颜色、纹理和局部几何。`H_visual` 是 LLM 学到的中间条件/规划表示，不要求直接等于 VAE latent。真正的目标是让 generator 一步生成正确的 VAE latent。

因此：

> Semantic visual tokens ≠ fine-detail VAE latents。

有输入图片时，同一张图可以同时产生 semantic tokens 和 source VAE latent tokens：前者帮助理解“图里有什么、指令要改什么”，后者提供颜色、纹理和空间细节。两者只是同一个生成模型的条件输入；输出端始终预测完整 target latent grid，不复制 source patch。

## 3. Stage 1：训练或选定 Continuous VAE

### 数据

只需要图片，不需要 caption：

- 高质量自然图片、人物、文字、插画和复杂纹理。
- 多种宽高比和多分辨率。
- 过滤损坏、低清、严重压缩和重复样本。

### 训练

```text
Image -> VAE Encoder -> Continuous Latent Grid -> VAE Decoder -> Reconstruction
```

首轮正式实验采用 `f8c16` 和保持宽高比的动态 bucket；原始图片不按尺寸过滤，单个训练
样本则由等价 `512×512` 的像素预算约束显存。基线只使用 L1 + KL + VGG perceptual。
PatchGAN 可能让局部纹理更锐，但也可能引入幻觉、模式覆盖和训练不稳定，尤其会伤害编辑
中的像素保持，因此不是必需组件。等无 GAN 基线收敛后，再用同一 validation split 做
“无 GAN / 低权重且延迟启用 GAN”的严格消融，由 LPIPS、rFID、PSNR/SSIM 和人评共同决定。

VAE 主体是全卷积模型：Conv2d、残差块、GroupNorm 和逐级下/上采样，bottleneck 另有一个
线性复杂度 SpatialMixer。它能处理任意高宽并自动补齐到 f8 倍数；“任意原图参与”与
“单步训练不设显存上限”是两件不同的事。

比较 16×/32× 空间压缩率，报告重建质量、latent 数、encode/decode 延迟和显存。产物是冻结的 VAE checkpoint。若现成 VAE 已同时达到质量和延迟目标，Stage 1 可以跳过。

## 4. 可选 Warm-up：只为稳定接口，不是主训练阶段

随机初始化的新 projector/head 直接向预训练 LLM 传梯度，可能造成训练开局不稳。可以进行很短的 warm-up：

```text
冻结：LLM、Semantic Image Encoder、VAE
训练：Understanding Projector、Source-Latent Projector、
      visual query、Visual Latent Head、One-step Generator
```

Warm-up 只确认 shape、loss、梯度和基本对齐，不能承担最终视觉 latent 学习。达到预设步数或 loss 门槛后必须进入 Stage 2，解冻 LLM LoRA/选定层。

## 5. Stage 2：统一多模态预训练

这是基础能力形成阶段，也是最重要的阶段。

### 5.1 准备什么数据

同一训练过程中混合四类数据：

| 数据 | 示例输入→输出 | 作用 |
| --- | --- | --- |
| 纯文本 | text prefix → text continuation | 保持语言能力，防止只在短 caption 上退化 |
| 视觉理解 | image + question → text answer/caption | 训练 Semantic Encoder 接口和 LLM 图片理解 |
| 视觉生成 | caption → target image | 联合形成 `H_visual` 和一步 generator |
| 交错图文 | image/text/image/text → next text or image | 学习多图上下文和统一序列关系 |
| 图片自条件 | source image + neutral instruction → same target image | 训练 source latent 条件和“未要求变化则保持”的基础能力 |

仅使用 caption→image 不够：它不会直接训练输入图片 projector，也容易让 LLM 只适应非常短的文本分布。

### 5.2 联合训练什么

```text
理解路径：
Image -> Frozen Semantic Encoder -> Understanding Projector -> Adapted LLM -> Text Head

可选 source 细节条件：
Source Image -> Frozen VAE Encoder -> Source-Latent Projector -> Adapted LLM

生成路径：
Text + internal Visual Query Grid -> Adapted LLM -> H_visual
  -> Visual Latent Head -> One-step Generator -> Predicted VAE Latents

训练监督路径（不属于模型输入）：
Target Image -> Frozen VAE Encoder -> Target VAE Latents
```

生成 loss 必须沿完整路径回传：

```text
L_generation
  -> One-step Generator
  -> Visual Latent Head
  -> LLM LoRA / selected layers
  -> visual queries + 2D position
```

联合训练：

- Understanding Projector。
- Source-Latent Projector。
- visual query、二维位置和 modality/role embedding。
- LLM LoRA 或选定 transformer layers。
- Visual Latent Head。
- One-step Visual Generator。

默认冻结：

- Semantic Image Encoder。
- VAE Encoder + Decoder。

完整 LLM 全量微调作为质量上限对照；V1 成本优先方案先用 LoRA 或顶部/底部选定层解冻。不能把“永久冻结 LLM”写成正式方案。

### 5.3 Joint loss

```text
L_stage2 =
    λ_text       * L_language
  + λ_understand * L_image_to_text
  + λ_visual     * L_visual_latent_aux
  + λ_gen        * L_one_step_generation
```

`L_visual_latent_aux` 只用于稳定 Visual Latent Head，不应强迫 LLM hidden state 等同于原始 VAE latent。最终生成约束由所选 MeanFlow/Shortcut/adversarial/direct baseline objective，以及可选的 decode-space perceptual loss 提供。

### 5.4 Stage 2 的验收

- 输入图片能被 caption、VQA、OCR/grounding 评测验证。
- 同一 LLM 能根据文字形成可用 `H_visual`，而不是由后置 generator 忽略 LLM。
- generator 保持 1 NFE，能够输出可解码 VAE latent。
- 纯文本能力没有明显退化。
- 生成 loss 对 LLM LoRA/选定层、visual query 和 generator 都有非零且稳定梯度。

Stage 2 的产物已经是一个能理解图片、能基础文生图的 Multimodal Base Model。

## 6. Stage 3：多模态指令微调

你的理解基本正确：Stage 3 用多样任务让模型在不同指令和上下文下稳定执行正确行为。但它不是多套任务 head，也不是到这一步才形成视觉 latent。

### 6.1 数据

| 数据类型 | 最小字段 | 训练目标 |
| --- | --- | --- |
| 纯文本指令 | `instruction + response` | 保持对话、推理和格式遵循 |
| 图片理解 | `input_image + question + answer` | caption、VQA、OCR、grounding、多图理解 |
| 文生图 | `instruction + target_image` | 遵循复杂生成指令 |
| 图片编辑 | `source_image + instruction + target_image` | 根据 source latent 生成完整 target，学习只改变指令要求的内容 |
| 局部补全 | `incomplete_image + instruction + target_image` | 只根据不完整图片和文字生成完整 target image |
| 多图参考 | `reference_images[] + instruction + target_image` | 主体、风格、布局和关系参考 |

这些数据不会触发不同的模型路径。统一训练样本都可写成：

```text
instruction + optional source/reference images
  -> same multimodal LLM
  -> same One-step Visual Generator
  -> complete target VAE latent grid
  -> complete new output image
```

编辑数据中，target 通常与 source 大部分相同。全图生成 loss 会学习这种分布；还可以在未要求变化的区域增加 preservation loss，但不能把 source patch 在 runtime 硬复制进 target。

需要持续回放 Stage 2 的基础图文对和纯文本数据，避免 instruction tuning 导致生成质量、视觉理解或语言能力遗忘。

### 6.2 训练

加载 Stage 2 checkpoint，继续以更低学习率联合训练：

- LLM LoRA/选定层。
- Understanding/Source-Latent Projector。
- visual query、二维位置和 role embedding。
- Visual Latent Head + 同一个 One-step Generator。

Semantic Image Encoder 和 VAE 默认继续冻结。Stage 3 可以调整不同 loss 和数据的采样比例，但不能向模型输入 `generate/edit/inpaint` task mode；模型语义输入始终只有文字和可选图片。输出尺寸由 LLM 图片 header 在内部确定，Generator 随机性也在内部采样。无论哪种数据，监督目标都是完整 target VAE latent grid。

### 6.3 Stage 3 真正解决的问题

- 理解自然语言中“生成、修改、保留、参考”的意图。
- 在输入图、多图和文字交错时选择正确的信息。
- 遵守复杂约束、输出尺寸和结构协议。
- 平衡生成、编辑、补全、图片理解与纯文本能力。
- 让同一个 checkpoint 在不同任务分布下稳定，而不是新增模型分支。

## 7. 统一数据 Manifest

```json
{
  "messages": [
    {"role": "user", "content": ["source.jpg", "make the sky darker"]},
    {"role": "assistant", "content": ["target.jpg"]}
  ],
  "input_images": ["source.jpg"],
  "target_image": "target.jpg",
  "task_name": "metadata_only_not_model_input"
}
```

`task_name` 只用于数据统计、采样和评测，不能作为模型 mode token。
`target_image` 只在训练时作为监督标签；推理时模型不会收到 target image 或其他目标侧输入。

## 8. 网络资料给出的直接指导

- [LLaVA](https://arxiv.org/html/2304.08485) 只在 feature alignment 阶段冻结 vision encoder 和 LLM、训练 projector；第二阶段会继续更新 projector 与 LLM。
- [VILA](https://arxiv.org/abs/2312.07533) 的消融指出，冻结 LLM 虽能得到一定 zero-shot 表现，但深层对齐和 in-context learning 需要更新 LLM。
- [MetaMorph](https://arxiv.org/html/2412.14164) 先预训练视觉 adapter，随后除 vision backbone 外微调整个模型；其结果显示视觉理解与视觉生成联合训练明显优于仅生成训练。
- [Janus](https://arxiv.org/html/2410.13848) 在短暂 adaptor warm-up 后解冻 LLM 做统一预训练，并把理解 encoder 与生成 encoder 解耦，因为两者所需表示粒度不同。
- [Transfusion](https://arxiv.org/html/2408.11039) 直接用文本 loss 和连续图片 loss 联合优化同一个 transformer，说明共享主干需要真正接收视觉梯度，而不是只作为冻结 prompt encoder。
- [Pre-trained Language Models Do Not Help Auto-regressive Text-to-Image Generation](https://aclanthology.org/2024.emnlp-main.75/) 提醒我们：把语言 LLM 直接套到图片 token 上并不会自然得到优势，必须认真设计跨模态训练和保留纯文本数据。

这些工作不能直接证明“我们的一步 generator 一定成功”，但共同支持本路线的三个修正：LLM 需要适配、理解/生成视觉表示需要解耦、理解与生成数据需要在基础多模态阶段联合出现。

## 9. 仍需最小消融确认

在 256px 小模型上对比：

1. 永久冻结 LLM vs LLM LoRA vs 选定层解冻。
2. 只用 VAE latent 作为图片输入 vs Semantic Encoder + Projector。
3. 仅生成数据 vs 理解+生成+纯文本联合数据。
4. `H_visual` 直接回归 VAE latent vs 经 Visual Latent Head + One-step Generator。
5. 共享理解/生成 projector vs 解耦 projector。

只有这些小规模实验通过后，才扩大到 512/1024 分辨率。

## 10. Artifact 隔离

```text
v1/outputs/vae/
v1/outputs/interface_warmup/
v1/outputs/multimodal_base/
v1/outputs/instruction_tuning/
v1/outputs/evals/
```

不得读取或覆盖 V2 的 optimizer、训练配置和 checkpoint。
