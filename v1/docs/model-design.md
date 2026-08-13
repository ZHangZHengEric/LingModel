# LingModel V1 模型设计

> 状态：架构与实现基线。V1 工程计算图、统一数据流、训练/推理入口已经实现；具体一步 objective 与质量规模仍待真实数据实验决定。

## 1. 目标与边界

V1 的唯一产品目标是：**以一次生成网络前向，低成本、极快地生成或修改图片。**

V1 采用成熟语言模型初始化唯一主干，不从零训练 Ling 自研语言 backbone。外部语义输入只有文字和可选图片；文本 token、输入图片的两类内部表示、图片结构 token 和内部创建的目标 visual query 都进入同一个 LLM token stream。LLM 后面只为目标视觉位置增加 Visual Latent Head、One-step Visual Generator 和 VAE Decoder。多模态预训练时必须让生成 loss 回传到 LLM 的 LoRA 或选定层，使目标视觉 hidden states 与 generator 联合形成；不能把整个 LLM 永久冻结。语音如有需要直接接成熟组件。视频和原生视频 Agent 属于 V2。

V1 的部署路径固定为：

```text
一次 LLM 上下文计算 + visual-query continuation（复用 prefix KV）
  + 一次视觉生成 head 前向（1-NFE）
  + 一次 VAE Decoder
  = 一张输出图片
```

这里的“一步”特指图片生成网络只调用一次，不把 LLM 的 header/query continuation 和最终 decoder 计作生成迭代。

## 2. 统一模型抽象

模型层不区分文生图、图片编辑、variation、inpainting 等模式。V1 只学习一个任务：

> 给定全部上下文，生成一张完整的新图片，即预测完整的目标连续二维 latent patch 网格。

统一表示为两步：

```text
source_semantic_tokens = SemanticEncoder(input_image)  # optional
source_vae_latents = VAEEncoder(input_image)            # optional
image_header = AdaptedLLM(text, source_semantic_tokens, source_vae_latents)
target_visual_queries = RuntimeAppendQueries(image_header)  # internal
H_visual = AdaptedLLM.continue(target_visual_queries)
target_latents = VisualGenerator(H_visual, internal_random_state)
```

所有场景使用同一个 LLM 主干、同一个视觉生成 head，并且始终输出完整目标网格：

- 没有输入图片时，LLM 只根据文字产生图片 header 和完整图片，自然成为文生图。
- 有输入图片和修改指令时，source semantic tokens 与 source VAE latents 作为条件，模型仍生成一张完整新图片，自然成为图片编辑。
- 输入图片本身包含空洞/遮挡并由文字描述补全要求时，模型仍生成完整新图片，自然成为补全。
- 有多张输入图片，自然成为多参考生成。

这些只是上下文不同，不是模型内部的不同模式。编辑时大部分区域不变化，是模型从 `source + instruction -> target` 数据中学到的条件映射，不是 runtime 把已知 patch 复制到输出。

## 3. 总体结构

![LingModel V1 统一视觉理解与一步生成结构](assets/lingmodel-v1-unified-vision-architecture-v5.png)

**图 1｜LingModel V1 总体结构。** 模型唯一的语义输入是文字和可选输入图片。输入图片内部产生高层 semantic tokens 和精细 source VAE latents，经各自 projector 后全部进入 LLM。LLM 先产生图片尺寸 header，runtime 据此在内部追加完整 visual query 网格；这不是用户输入。Generator 只读取 LLM 产生的 `H_visual`，随机状态也只在 Generator 内部采样。无论文生图、编辑还是补全，都生成一张完整新图片。

```text
Text tokens -------------------------------------------------------+
Input image -> Semantic Image Encoder -> Understanding Projector --+
           -> VAE Encoder -> Source-Latent Projector ---------------+--> Adapted LLM
Internal full visual-query grid from LLM image header -------------+       |
                                                                         +--> LM Head -> Text
                                                                         |
                                                                         +--> H_visual
                                                                                |
                                                                     Visual Latent Head
                                                                                |
                                                                    One-step Generator
                                                                                |
                                                                     continuous VAE latent
                                                                                |
                                                                        VAE Decoder
                                                                                |
                                                                           Output image
```

VAE 可以独立训练，但多模态主干、视觉输入接口和 Visual Generator 不能完全割裂训练。正式多模态预训练时，图片理解 loss、目标 latent loss 和一步生成 loss 共同更新视觉接口、LLM LoRA/选定层及 generator。只有 Semantic Image Encoder 与已验收的 VAE 默认冻结。

当前工程基线已实现上述计算图。生产默认配置使用 Qwen3-0.6B decoder-only LLM、SigLIP2 semantic encoder、约 149.8M 参数的非对称 f8c16 VAE，以及 direct stochastic one-step generator。这个 direct objective 是验证数据流、训练闭环和 1-NFE 部署的基线，并不代表 MeanFlow/Shortcut 的质量选择已经完成。

## 4. 可变尺寸 Continuous Image Codec

V1 只训练或采用 image-specific continuous codec，不训练 image/audio/video 统一 VAE。

Codec 按固定像素边长的感受野压缩图片。图片尺寸可变，因此 latent patch 数量也可变：

```text
grid_h = ceil(original_h / compression_stride)
grid_w = ceil(original_w / compression_stride)
num_patches = grid_h × grid_w
```

例如空间压缩率为 16×：

| 原图 | Latent 网格 | Continuous patch 数 |
| --- | ---: | ---: |
| 512×512 | 32×32 | 1024 |
| 512×768 | 32×48 | 1536 |
| 768×512 | 48×32 | 1536 |
| 1024×1024 | 64×64 | 4096 |

当原始宽高不能整除压缩步幅时，encoder 先 pad；decoder 输出 padded 尺寸，再裁剪回 `original_h × original_w`。

### 4.1 16× 与 32× 候选

| Codec | 512×512 latent 网格 | 1024×1024 latent 网格 | 定位 |
| --- | ---: | ---: | --- |
| 16× 空间压缩 | 32×32 | 64×64 | 质量基线 |
| 32× 空间压缩 | 16×16 | 32×32 | 速度候选 |

最终压缩率暂不锁死。先在同一数据和 decoder 预算下比较重建质量、token 数、解码延迟与显存。

Codec 输出是连续向量：

```text
Z ∈ R^(grid_h × grid_w × latent_dim)
```

VQ 和离散 codebook 不作为 V1 主路径。

### 4.2 Codec 是质量上限

必须先验收：

```text
real image -> codec encoder -> continuous patches -> codec decoder -> reconstruction
```

指标包括 rFID/FID、LPIPS、PSNR、SSIM、人脸、手、小字、细线、高频纹理、encode/decode 延迟和峰值显存。生成器无法恢复 codec 已经丢失的信息。

## 5. 统一图片 Token 协议

用户或上层产品只提交图片本身。Serializer 在模型内部把每张输入图片展开为两个有明确 role 的连续表示块，并把它们都送入同一个 LLM；这不是两份用户输入，也不是两条任务路径：

```text
<input_image_start> <original_h> <original_w>
  <semantic_start> <semantic_grid_h> <semantic_grid_w>
    <image_row> s_0_0 s_0_1 ...
    ...
  <semantic_end>
  <source_latent_start> <codec_id> <latent_grid_h> <latent_grid_w>
    <image_row> z_0_0 z_0_1 ...
    ...
  <source_latent_end>
<input_image_end>
```

其中：

- 边界、行标记和宽高 metadata 是内部插入的离散结构 token。
- `s_i_j` 来自 Semantic Image Encoder + Understanding Projector，偏高层语义。
- `z_i_j` 来自同一输入图片的 VAE Encoder + Source-Latent Projector，提供颜色、纹理和空间细节。
- 两类视觉位置都是连续 embedding，不属于语言词表，不经过 softmax，并通过 modality/role embedding 区分；两类 encoder 的网格尺寸可以不同。
- `<image_row>` 用于显式表达二维行边界和格式检查。
- 各自 header 中的 `grid_h × grid_w` 是该表示的权威网格形状，不能只从 patch 总数猜宽高比。
- 行标记由 serializer/runtime 确定性插入，不要求图片生成器随机预测。

输出端只使用一种目标图片协议；目标连续位置是 visual query，而不是 target image 或 target latent 输入：

```text
<output_image_start> <codec_id> <original_h> <original_w> <grid_h> <grid_w>
<image_row> q_0_0 q_0_1 ... q_0_(W-1)
<image_row> q_1_0 q_1_1 ... q_1_(W-1)
...
<output_image_end>
```

输出图片的尺寸也不是额外的用户输入：

- 编辑/补全时，LLM 从输入图片结构中继承宽高。
- 文生图时，LLM 根据文字先输出 `<image_start>` 和宽高 header；文字未指定时输出产品默认尺寸。
- runtime 读到 header 后，内部追加 `grid_h × grid_w` 个 visual query，并复用 prefix KV cache 让 LLM 继续计算 `H_visual`。

因此目标图片始终占据完整 visual query 网格，但这些 query 是模型内部 continuation，不是用户提供的 geometry，也不携带已知 target patch。每个目标位置只由 learned query 和二维位置组成：

```text
target_slot[i,j] =
    visual_query[i,j]
  + row_embedding[i]
  + column_embedding[j]
  + target_modality_embedding
```

若有输入图片，source semantic tokens 与 source VAE latent tokens 作为前文上下文供全部目标 query 读取。补全位置和编辑范围完全由输入图片内容及文字指令表达，不再接受 mask、knownness 或 target geometry。

随机状态只在 One-step Visual Generator 内部采样，不作为 LLM token 或额外语义输入。

暂不增加 `<image_row_end>`。`<image_row>` 加对应 header 中固定的 `grid_w` 已能无歧义地确定每一行；如后续流式解析确实需要，再增加结束标记。

## 6. Position Encoding

保留成熟语言模型原有的一维 position encoding，不修改其语言 attention 主体。图片 patch 额外加入二维位置：

```text
image_hidden[i,j] =
    role_specific_projector(z[i,j])
  + modality_embedding
  + row_embedding[i]
  + column_embedding[j]
```

随后仍进入原有的一维序列位置系统。三个信号各自负责：

- 原 LLM position：图片和文字在整个上下文中的前后顺序。
- row/column embedding：patch 在图片二维网格中的位置。
- `<image_row>`：可解析的结构边界。

二维 embedding 参数量很小，只作用于视觉位置，不要求重写全部语言 attention。若网格需要外推到训练未见尺寸，优先评估 2D RoPE、归一化坐标 Fourier features 或相对二维 bias，避免固定 learned table 超界。

## 7. One-step Visual Generator

### 7.1 推理合约已经确定

统一 token stream 先经过 LLM。视觉生成器只读取目标视觉位置的 LLM hidden states，并在内部采样随机状态，一次前向直接输出完整连续图片 latent：

```text
H = AdaptedLLM(unified_token_stream)
H_visual = select_target_visual_states(H)
V_condition = VisualLatentHead(H_visual)
Z_target = G_visual(V_condition, internal_random_state)
image = VAEDecoder(reshape(Z_target, grid_h, grid_w))
```

- `H_visual`：LLM 在目标视觉位置输出的上下文化 hidden states，已经融合文本、可选输入图片和编辑提示；它是中间规划/条件表示，不要求数值上等于 VAE latent。
- `V_condition`：Visual Latent Head 将 LLM hidden states 映射到 generator 的条件空间。
- `grid_h × grid_w`：来自 LLM 已经输出的图片 header，也等于 `H_visual` 的二维位置数量。
- `internal_random_state`：Generator 内部随机性，不是用户输入，也不绕过 LLM传递语义条件。

模型不输出离散 image token，也不逐 patch 自回归；每次都并行输出全部 `grid_h × grid_w` 连续目标 patch。编辑和补全也必须重新解码整张图片。

### 7.2 隐变量与 Generator 必须联合训练

目标视觉 hidden states 不是冻结语言模型自然就会产生的表示。正式多模态预训练时，生成 loss 必须沿完整路径反向传播：

```text
one-step generation loss
  -> One-step Visual Generator
  -> Visual Latent Head
  -> target H_visual
  -> LLM LoRA / selected LLM layers
  -> visual queries + 2D position
```

因此主方案不是“冻结整个 LLM，只训练后置 generator”。冻结 LLM 只允许作为很短的 projector/head warm-up，用来防止随机初始化的新模块在开局破坏预训练表示；warm-up 结束后必须解冻 LoRA、部分层或全量 LLM 做对照。

训练 objective 至少联合：

```text
L = λ_text * L_language
  + λ_understand * L_image_to_text
  + λ_visual * L_visual_latent
  + λ_gen * L_one_step_generation
```

`L_visual_latent` 可以作为辅助稳定项，但不能强迫 `H_visual` 本身复制原始 VAE latent；最终约束来自 generator 输出与目标 VAE latent/图片之间的 loss。

### 7.3 随机性的角色

开放文生图中，同一句描述对应多张合理图片，因此仍需要随机变量表达多样性。但随机噪声不是图片内容，也不直接送入 decoder：

```text
internal random state
       |
       v
one-step generator
       |
       v
valid image latent Z_final
       |
       v
codec decoder
```

图片编辑时，source semantic tokens 与 source VAE latents 已经提供大量信息；随机状态只负责指令和原图没有确定的部分。模型结构不因此切换模式。

需要比较三种 Generator 内部随机接口：

1. 每个未知目标 patch 一个同维随机向量。
2. 少量全局 stochastic tokens，再广播到二维网格。
3. 全局 stochastic tokens + 低维 per-patch residual noise。

若产品 API 未来暴露 seed，它只是采样控制参数，不属于模型的文字/图片语义输入；固定 seed 必须得到可复现输出。

### 7.4 一步训练方法尚未锁定

架构要求是 1-NFE，但训练 objective 暂不绑定某一种算法。优先比较：

| 候选 | 优势 | 主要风险 | V1 定位 |
| --- | --- | --- | --- |
| MeanFlow | 从头训练一步映射，不要求教师或蒸馏 | 条件编辑和可变网格需自行验证 | 首选候选 |
| Shortcut Model | 同一网络可学习不同跨步长度，默认一步 | 训练目标与实现更复杂 | 可靠性候选 |
| Conditional GAN / adversarial generator | 真正一次前向，延迟低 | 训练不稳、模式覆盖风险 | 对照实验 |
| Direct stochastic regression | 实现最简单 | 容易忽略随机变量、输出均值化 | 必做下界基线 |
| One-step distillation / ADD | 可继承强教师质量 | 需要教师和额外训练链 | 若从头一步失败的备选 |

当前不把传统多步 Flow 设为 V1 产品路径。允许用多步教师做研究对照或蒸馏，但 V1 发布模型必须满足一次生成网络前向。

## 8. 生成、编辑、补全都是完整图片生成

三个场景使用完全相同的输出定义：

```text
Z_target ∈ R^(grid_h × grid_w × latent_dim)
output_image = VAEDecoder(Z_target)
```

- 文生图：没有 `Z_source`，LLM 根据文字产生图片 header 和 `H_visual`，Generator 生成完整 `Z_target`。
- 图片编辑：输入 `Z_source + instruction`，模型预测完整 `Z_target`；未修改区域通过训练学会接近 `Z_source`。
- 图片补全：输入带空洞/遮挡的 source image 和文字要求，模型仍预测完整 `Z_target`。

不存在 edit head、inpaint head、known-patch copy 或“只预测变化区域”的 runtime 分支，也不输入额外 mask。模型从输入图片本身和文字中判断需要补全或修改的位置。

编辑训练可以对整张目标图计算生成 loss，并对应保持区域增加更高权重：

```text
L_edit = L_full_target_generation
       + λ_preserve * L(output_unchanged_region, source_unchanged_region)
```

这仍然训练完整输出。`L_preserve` 只教模型哪些内容通常应该保持，不改变推理结构，也不保证逐像素硬复制。

## 9. 理解输入图片与生成输出图片

理解输入图片与生成输出图片需要的粒度不同，V1 默认使用解耦视觉路径：

```text
理解路径：input image -> semantic image encoder -> understanding projector -> LLM

生成路径：target visual queries -> adapted LLM -> visual latent head
                                      -> one-step generator -> VAE latent

细节条件：source image -> VAE encoder -> source-latent projector -> LLM
```

Semantic Image Encoder（如 SigLIP/CLIP/DINO 系）负责对象、属性和关系等高层理解；VAE 负责颜色、纹理和几何等可重建细节。同一输入图片可以同时产生 semantic tokens 和 source VAE latent tokens，两者作为普通上下文在同一个 LLM 内融合。它们不是两套编辑/生成模型，也不对应两条输出路径。

默认先冻结成熟 Semantic Image Encoder，只训练 Understanding Projector；如果领域差异大，再对 image encoder 最后若干 block 加 LoRA 或小学习率解冻。Projector 必须在图片描述、VQA、grounding 等理解数据上训练，不能只依靠文生图 loss 顺带学会图片理解。

## 10. V1 不做什么

- 不训练 Ling 自研语言/Agent backbone。
- 不训练 image/audio/video 统一 VAE。
- 不从零预训练 Ling 自研 LLM；但允许并要求多模态 loss 更新成熟 LLM 的 LoRA 或选定层。
- 不做逐 patch 自回归图片生成。
- 不在模型层建立 create/edit/variation 分支。
- 不做 1M context、memory、retrieval。
- 不做原生视频生成或视频 Agent。
- 不直接复用 V2 当前的 `N` 个空图片占位 token 条件方案。

## 11. 已定与待定

### 已经确定

- V1 使用成熟语言模型初始化唯一主干，多模态阶段联合训练其 LoRA/选定层与视觉模块。
- 图片理解使用 Semantic Image Encoder + Understanding Projector；图片生成使用独立 VAE latent 路径。
- 输入视觉 token 经过 LLM；LLM 之后只接一个共享 One-step Visual Generator 和 VAE Decoder。
- 只做 image-specific continuous codec。
- 图片是可变数量的连续二维 patch token。
- 输入图片的语义表示与 source VAE latent 使用带 role 的内部结构块；输出使用完整 visual query 网格协议。
- 保留语言模型一维 position，图片增加二维 position。
- 模型只有统一的完整图片生成抽象；编辑和补全也输出完整新图片。
- 发布推理为 1-NFE generator + 1 次 decoder。

### 仍待实验决定

- 16× 还是 32× codec，或是否保留质量/速度两档。
- 一步 objective 最终选 MeanFlow、Shortcut 还是其他方法。
- Generator 内部随机性使用全网格噪声还是少量全局 seed embedding。
- LLM 采用 LoRA、选定层解冻还是全量微调，以及各自的质量/成本差异。
- Semantic Image Encoder 永久冻结，还是只对最后若干层做参数高效适配。
- 首个目标分辨率、目标硬件和明确的延迟门槛。
- 首轮数据是否已经足够支持指令编辑和多参考生成。

## 12. 最小验证实验

先用相同 codec、参数量、256px 数据和文本条件比较：

1. Direct regression。
2. Conditional adversarial one-step。
3. MeanFlow one-step。
4. Shortcut 的 1-step 输出。

统一报告：重建上限、FID/rFID、CLIP/人评对齐、多样性、编辑保持度、1-NFE 延迟、decoder 延迟、显存和训练稳定性。通过实验再正式锁定一步方法。

## 13. 参考路线

- [MeanFlow](https://arxiv.org/abs/2505.13447)：从头训练的一步平均速度生成。
- [Shortcut Models](https://arxiv.org/abs/2410.12557)：同一网络学习可变跨步长度。
- [GigaGAN](https://arxiv.org/abs/2303.05511)：一次前向文本生成图片与 latent 编辑。
- [Adversarial Diffusion Distillation](https://arxiv.org/abs/2311.17042)：1–4 步教师蒸馏备选。
- [Transfusion](https://arxiv.org/abs/2408.11039)：统一序列中连续图片表示与模态专用编解码。
- [LLaVA](https://arxiv.org/abs/2304.08485)：先冻结 backbone 训练 projector，再解冻 LLM 做端到端视觉指令微调。
- [VILA](https://arxiv.org/abs/2312.07533)：指出长期冻结 LLM 会限制深层视觉—语言对齐和 in-context learning。
- [MetaMorph](https://arxiv.org/abs/2412.14164)：先预训练视觉 adapter，再联合微调 LLM；理解与生成数据联合训练优于仅生成数据。
- [Janus](https://arxiv.org/abs/2410.13848)：理解和生成采用不同视觉编码路径，在统一 transformer 中处理。
