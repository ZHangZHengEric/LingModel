# LingModel 模型设计

## 1. 定位

LingModel 是一个端到端多模态 Agent 模型架构。它的目标是探索小模型能力上限：在 100M 参数起步的规模内，同时支持长上下文、多模态输入、原生图像生成、工具调用、屏幕操作、记忆和任务执行。

本文档只讨论模型设计，不讨论数据来源、训练流程、SFT、后训练、评估体系和工程基础设施。

最终结论：

- 不采用 Global Workspace 作为核心结构。
- 上下文管理采用 `Local Attention + Segment Slots + Token Block Retrieval + Recurrent Memory`。
- 不采用 Scratch Tokens 作为核心结构。
- Token Block Retrieval 是模型层内学出来的可选 attention，不由应用层 token 或 action 类型触发。
- 不设计专门的 retrieve token。检索是模型内部 attention 行为，不是 Token Stream 里的应用指令。
- Position Encoding 采用混合方案：`block-local RoPE + segment position + retrieval distance bias + modality position`。
- Adaptive Compute 体现为 learned retrieval bandwidth，而不是每个 token 动态跑不同层数。
- 所有 token 使用同一套推理图；不同 token 的差异只来自 learned gates 的激活强弱和检索带宽。
- 图像生成是模型原生输出能力，不作为外部工具。
- 100M、1B、10B 共享同一抽象架构，只扩大容量、带宽和专家化程度。

## 2. 总体架构

LingModel 的核心是一个统一 Token Stream，加上三类长上下文结构：

- Recent Window：最近 token，走局部 causal attention。
- Segment Slots：每个上下文块生成的摘要、索引和路由 token。
- Recurrent Memory：随着上下文推进持续更新的压缩状态。

模型整体结构：

```text
Text / Image / Audio / Video / Screen / Document
        |
        v
Modality Codecs and Projectors
        |
        v
Unified Token Stream
        |
        +--> Recent Local Attention
        |
        +--> Learned Retrieval Gate
        |        |
        |        +--> Segment Slot Scoring
        |        |
        |        +--> optional top-k Token Block Attention
        |
        +--> Recurrent Memory
        |
        v
Shared Recurrent Reasoning Trunk
        |
        +--> Text Head
        +--> Agent Action Head
        +--> Image Latent Generation Head
        +--> State / Memory Head
        +--> Coordinate Head
```

核心原则：

- token 细节永远保留在原始 token blocks 中。
- Segment Slots 只负责索引、摘要和路由，不替代原始 token。
- Recurrent Memory 负责流式长程状态，不承担精确检索。
- 是否读取远端 block 由模型层内的 retrieval gate 学习决定。
- 需要细节时，模型先用 Segment Slots 找 block，再回到 token-level attention。
- 应用层不控制检索。检索不对应任何特殊输入 token。

## 3. Token Stream

Token Stream 是模型的主序列。所有输入、输出和动作都进入同一个序列。

事件类型：

- text tokens。
- role tokens：system、user、assistant、tool、observation。
- turn boundary tokens：turn start、turn end。
- image input tokens。
- image generation tokens。
- audio tokens。
- video frame tokens。
- screen tokens。
- document layout tokens。
- tool call tokens。
- tool result tokens。
- memory read/write tokens。
- state tokens。

LingModel 使用显式 turn boundary。一次 assistant 生成结束由专用 token 表达：

```text
<|user|>
...
<|end_turn|>
<|assistant|>
...
<|end_turn|>
```

结构化动作也有自己的边界：

```text
<|tool_call|>{"name":"read_file","arguments":{"path":"..."}}<|end_tool_call|>
<|image_gen_start|>{"width":512,"height":512,"codec":"ling-vq-v0"}<|image_latents|>
... visual tokens ...
<|image_gen_end|>
<|task_done|>
```

模型生成停止不依赖单一 EOS，而依赖动作类型：

- `<|end_turn|>`：当前 assistant 消息结束。
- `<|end_tool_call|>`：工具调用结束，runtime 执行工具。
- `<|image_gen_end|>`：图像 latent 生成结束，decoder 接管。
- `<|task_done|>`：模型判断整个任务完成。

## 4. 长上下文管理

LingModel 的长上下文设计只有四个组成部分。

### 4.1 Recent Window

Recent Window 保存最近一段 token，使用标准局部 causal attention。

用途：

- 当前对话连贯性。
- 近期工具结果。
- 最近代码片段。
- 当前图像生成或动作输出。

100M 阶段 recent window 目标为 4K-16K。1B/10B 阶段扩大到 32K 或更高。

### 4.2 Segment Slots

长上下文按固定 block 切分。每个 block 生成少量 Segment Slots。

默认设定：

- block size：512 或 1024 tokens。
- slots per block：2-8。
- slot hidden size 与模型 hidden size 相同。
- slot 保存 block 摘要、检索 key、时间位置和 block 指针。

Segment Slots 的形成方式是 block 内的 learned summary tokens：

```text
<block_start>
token_1 token_2 ... token_N
<seg_slot_1><seg_slot_2>...<seg_slot_k>
<block_end>
```

这些 slot 在 block 内通过 attention 读取原始 tokens，最后成为该 block 的压缩表示。

Segment Slot 的职责：

- 让模型知道这个 block 大概是什么。
- 作为内部检索索引。
- 为 top-k block retrieval 提供排序分数。
- 指向原始 token block，供后续 token-level attention 回读细节。

Segment Slot 不负责：

- 替代原始 token。
- 存储所有细节。
- 作为最终答案来源。

### 4.3 Learned Token Block Retrieval

Token Block Retrieval 是 Transformer 层内部的可选 attention 分支。它不由应用层显式触发，也不依赖任何特殊 retrieve token。

在带 retrieval 的层里，当前 token hidden state 产生两个东西：

- retrieval gate：是否需要读取远端 token blocks。
- retrieval query：对 Segment Slots 打分的 query。

流程：

```text
current token hidden state
        |
        v
retrieval gate
        |
        +-- gate below threshold -> skip retrieved block attention
        |
        v
score all visible segment slots
        |
        v
select top-k segment slots
        |
        v
retrieve corresponding token blocks
        |
        v
token-level attention over selected blocks
```

这样模型先做便宜的 slot-level routing，再做昂贵但精确的 token-level reading。

这是 LingModel 的内部 RAG，但它不是外部向量库：

- 索引由模型内部 Segment Slots 产生。
- 被检索的是当前 context 内的原始 token blocks。
- 检索结果直接进入 attention，而不是拼接成外部 prompt。
- 是否检索、检索哪些 block、检索多少 block 都由模型参数学习。
- 应用层只提供 Token Stream，不负责决定模型该看哪些历史 block。

为了保持推理高效，retrieval 只放在部分层，不放在每一层：

- 100M：每 3-4 层一个 retrieval layer。
- 1B：每 2-3 层一个 retrieval layer。
- 10B：可用更多 retrieval layers，并增加 top-k。

### 4.4 Recurrent Memory

Recurrent Memory 是随上下文流动持续更新的压缩状态。

它负责：

- 长程主题。
- 当前任务状态。
- 已读文件或页面的粗摘要。
- 多模态全局状态。
- 工具执行历史。
- 冲突和优先级信息。

它不负责：

- 精确查找某个 token。
- 替代 Segment Slot retrieval。
- 存储完整事实细节。

Recurrent Memory 类似流式状态。每处理一个 block，模型用 block slots 和少量 summary 更新 memory：

```text
memory_t = update(memory_{t-1}, segment_slots_t, block_summary_t)
```

这个设计吸收 Kimi 类 linear/recurrent memory 的优点：超长上下文里保留持续状态，不让 KV cache 无限膨胀。

## 5. Position Encoding

LingModel 不使用单一全局绝对 position embedding。1M context、多模态输入和 token block retrieval 同时存在时，单一绝对位置既浪费，也不利于 extrapolation。

最终方案：

```text
token representation =
  token embedding
  + role/type embedding
  + modality embedding
  + block-local RoPE
  + segment position embedding
  + modality-specific position embedding
```

attention score 额外加入：

```text
retrieval distance bias
memory age bias
```

### 5.1 Block-Local RoPE

普通 Token Stream 使用 block-local RoPE。

规则：

- 每个 block 内 token 使用 1D RoPE。
- RoPE position 在 block 内从 0 开始。
- Recent Window 内也使用相同 1D RoPE。
- 不把 1M token 的绝对下标直接塞进 RoPE。

局部语法、短程依赖和生成连贯性主要依赖局部相对位置。远距离关系交给 Segment Position 和 Retrieval Distance Bias。

### 5.2 Segment Position

每个 block 有一个 segment id。Segment Slots 使用 segment position embedding。

规则：

- block size 固定为 512 或 1024 tokens。
- segment id 随上下文递增。
- Segment Slots 带有 segment position embedding。
- Segment Slot attention 使用 segment-level relative bias。

Segment Position 表达的是“这个 block 在长上下文中的位置”，不是 block 内 token 的细节位置。

### 5.3 Retrieval Distance Bias

当 token 通过 Segment Slots 读取 retrieved blocks 时，attention score 加 retrieval distance bias。

规则：

- selected block 内 token 继续使用 block-local RoPE。
- 当前 token 到 selected block 的距离用 segment distance 表示。
- segment distance 经过 log bucket 后变成 attention bias。
- 越近的 block 默认 bias 更强，但模型可以学习覆盖这个默认趋势。

这让模型知道 retrieved block 是最近内容、较早内容，还是非常久远的内容，同时不需要给每个 token 一个巨大的绝对位置编号。

### 5.4 Recurrent Memory Position

Recurrent Memory 不使用 token-level absolute position。

它使用：

- memory age embedding。
- update step embedding。
- decay gate。

Memory 表达的是流式状态的新旧程度，而不是某个具体 token 的绝对坐标。精确细节仍然通过 Segment Slots 找回原始 token block。

### 5.5 多模态位置

不同模态使用自己的位置编码，然后投影到统一 hidden space。

图像和屏幕：

- 2D position embedding。
- x/y 坐标分解编码。
- tile id embedding。
- region/bounding-box embedding。

音频：

- 1D temporal position。
- chunk id embedding。
- time bucket embedding。

视频：

- frame temporal position。
- frame 内 2D position。
- shot/scene segment position。

文档：

- page id embedding。
- region id embedding。
- x/y layout position。
- table row/column embedding。

多模态 position 不替代 Token Stream 位置。它只表达模态内部结构；进入 unified Token Stream 后仍遵守同一套 local/segment/retrieval position 规则。

### 5.6 设计结论

LingModel 的 position encoding 定为：

- 局部 token 顺序：block-local RoPE。
- 长上下文 block 顺序：segment position embedding。
- 跨 block 读取：retrieval distance bias。
- 流式记忆：memory age embedding。
- 图像/屏幕：2D position + tile/region embedding。
- 音频/视频：temporal position。
- 文档：page/region/table position。

这套设计保持所有 token 推理行为统一，同时避免把 1M context 强行压进单一绝对 position embedding。

## 6. Backbone

Backbone 是 shared recurrent causal Transformer。

每个 block 包含：

```text
local token attention
segment slot attention
learned retrieval gate
optional retrieved block attention
recurrent memory read
SwiGLU FFN
recurrent memory write gate
```

基础组件：

- RMSNorm。
- SwiGLU。
- GQA。
- block-local RoPE。
- segment position embedding。
- retrieval distance bias。
- local sliding attention。
- recurrent memory gate。
- learned retrieval gate。
- shared recurrent blocks。

100M 阶段采用参数共享：

- physical blocks：6-10。
- base recurrent depth：2。
- hidden size：768-1024。
- KV heads：2-4。

参数共享让模型用较少参数获得更深的有效计算。1B/10B 阶段逐步增加真实 depth，减少对共享 depth 的依赖。

## 7. Adaptive Compute

Adaptive Compute 在 LingModel v0 中具体表现为 Adaptive Retrieval Bandwidth。v0 不做 per-token dynamic depth，也不做开放式 halting loop。

最终设计：

- base pass 固定执行。
- 每个 token 经过相同的主干层数。
- 部分层带 learned retrieval gate。
- gate 决定是否额外读取远端 token blocks。
- gate 决定 retrieval bandwidth：不读、读少量 blocks、读更多 blocks。
- 不由应用层或特殊 action 类型控制。
- 推理图对所有 token 一致，retrieval gate 是图内分支，不是应用分支。

### 7.1 计算流程

每个 token 的基础计算流程保持固定：

```text
1. local attention:
   recent window

2. recurrent memory read:
   compact long-range state

3. retrieval layer, only in selected layers:
   current hidden state -> retrieval gate
   if gate is active:
      score segment slots
      select top-k blocks
      attend selected block KV

4. FFN and output head
```

因此 next-token decode 不需要应用层判断“现在该不该检索”。每个 token 都走同一套模型图，模型内部 hidden state 自己决定 retrieval gate 的激活。

### 7.2 Retrieval Gate

每个 retrieval layer 都有一个轻量 gate：

```json
{
  "retrieve_logit": "...",
  "topk_budget": "...",
  "retrieval_query": "..."
}
```

gate 的职责：

- 判断当前 hidden state 是否需要远端信息。
- 控制是否读取 retrieved block attention。
- 控制 top-k 预算。
- 产生用于 Segment Slots 打分的 query。

100M 阶段的结构规则是固定的：

```text
retrieval layer count: every 3-4 layers
top-k min: 0
top-k max: 8-16 blocks
gate threshold: fixed scalar
```

如果 gate 关闭，本层就只走 local attention + recurrent memory。  
如果 gate 打开，本层增加 selected block attention。

这里的 gate 是模型层内运算。它不会改变应用层输入格式，也不会要求 Token Stream 里出现检索命令。

### 7.3 Recurrent Depth 的角色

Recurrent depth 不用于“想不想继续想”的开放式循环。它是固定结构的一部分。

100M 阶段：

```text
base recurrent depth = 2
```

所有 token 都走相同 base recurrent depth，避免破坏并行和 KV cache。

Adaptive Retrieval Bandwidth 只体现在 retrieval bandwidth：

```text
easy token: local + memory
hard token: local + memory + selected block attention
```

### 7.4 为什么不做 token-level adaptive depth

token-level adaptive depth 会破坏并行和 KV cache：

- batch 内 token 路径不一致。
- KV cache 形状复杂。
- serving latency 不稳定。
- GPU 利用率下降。

LingModel 保持 token 主路径规则，只让 retrieval attention 成为可选分支。这比动态层数更简单，也更接近 KV cache 友好的 block-sparse attention。

## 8. 多模态输入

### 8.1 图像理解

图像输入使用轻量 image codec / patch encoder。

表示包含：

- patch tokens。
- tile position。
- 2D position。
- OCR tokens。
- region boxes。
- image summary slots。

图像 tokens 进入 Token Stream。图像 summary 同时写入 Segment Slots 和 Recurrent Memory。

### 8.2 音频输入

音频输入使用 log-mel spectrogram patch tokens。

表示包含：

- audio patch tokens。
- time position。
- speech/event type。
- segment summary。

音频 summary 写入 Recurrent Memory。语音内容进入 Token Stream，非语音事件保留为 audio event tokens。

### 8.3 视频输入

视频输入由 frame tokens、motion tokens 和 temporal tokens 组成。

表示包含：

- keyframe image tokens。
- temporal position。
- motion summary。
- scene/shot segment slots。

长视频按 segment 写入 Segment Slots 和 Recurrent Memory。

### 8.4 文档和屏幕输入

文档和屏幕是 Agent 的核心模态。

表示包含：

- pixels。
- OCR text。
- layout boxes。
- tables。
- UI element tree。
- cursor/focus state。
- scroll position。
- clickable region。
- page/region id。

屏幕和文档不只作为图片，也不只作为 OCR 文本，而是视觉、文本和结构混合 token。

## 9. 原生图像生成

LingModel 原生生成图像，不把图像生成当外部工具。

最终设计：

- 使用 continuous visual latent embeddings（默认，非离散 id）。
- 使用 **Flow Matching / Rectified Flow** 在 latent 上生成。
- 使用可训 image codec（encode/decode）；VQ 仅作消融。
- 不采用 diffusion U-Net 作为 v0 核心生成路径；flow 为连续生成头。

### 9.1 Image Codec

Image Codec 包含：

- conv patch-embed（共享卷积，保留邻域结构）。
- 网格上的 residual conv blocks。
- conv-transpose decode。
- 重建损失：L1 + 多尺度 + Sobel 梯度（感知代理，无额外依赖）。
- （可选）residual VQ，仅消融。

### 9.2 流匹配生成（快优先）

```text
prompt / context
        |
        v
backbone hidden（gen slots 条件）
        |
        v
轻量 Spatial DiT 速度场（patch 互相关注 + 2D 位置）
        |
        v
Euler ODE（默认 8 步；CFG 默认关）
        |
        v
image decoder → pixels
```

训练：`||v_θ(z_t,t,cond)-(z1-z0)||²`，cond dropout 以支持可选 CFG。  
推理默认 `flow_cfg_scale=1.0`（快）；要更跟 prompt 可设 `1.5~3`。

## 10. Agent Action

Agent action 是模型原生输出。

Action 类型：

- tool call。
- computer click。
- computer type。
- key press。
- scroll。
- drag。
- wait。
- file operation。
- memory read。
- memory write。
- image generation。
- image editing。
- final response。

Action head 生成结构化输出：

```json
{"action":"click","target":{"x":128,"y":420},"state":"open_settings"}
```

Action head 使用独立 grammar：

- JSON/action grammar。
- coordinate grammar。
- tool schema grammar。
- image generation config grammar。
- memory operation grammar。

工具调用不强制触发检索。是否读取远端上下文由 retrieval gate 学习决定。

## 11. Output Heads

LingModel 的输出 heads：

- text head：自然语言和代码。
- action head：工具、电脑操作、文件操作。
- image latent head：视觉 latent tokens。
- state head：任务状态和 completion 状态。
- memory head：memory read/write/update。
- coordinate head：屏幕和图像区域定位。

Heads 共享 reasoning trunk，但使用不同 grammar、projection 和 loss mask。

## 12. Scaling 设计

LingModel 从 100M 扩展到 1B、10B 时，不改变核心抽象。

扩展维度：

- hidden size。
- physical depth。
- recurrent depth。
- Segment Slots 数量。
- retrieval top-k。
- Recurrent Memory 容量。
- image codec 容量。
- modality heads 容量。
- sparse experts。
- multimodal resolution。

| 版本 / 配置文件 | 约参数量 | Backbone（结构优先） | Context | 图像生成 |
| --- | --- | --- | --- | --- |
| `ling_40m` | ~40M | H=384 L=6 hd=64 V=65K | 4K–8K + slots | latent64 / flow128×1 |
| `ling_63m` | ~63M | H=512 L=6 hd=64 V=65K | 8K–32K + retrieval | latent96 / flow192×2 |
| `ling_156m` | ~156M | H=768 L=12 hd=64 V=65K | 长上下文路线 | latent128 / flow256×2 |
| `ling_1b` | ~1.11B | H=2048 L=16 hd=128 V=65K | 更强 retrieval/memory | latent192 / flow512×2 |
| `ling_8b` | ~7.7B | H=4096 L=32 hd=128（LLaMA 形）V=65K | 大 memory bank | latent256 / flow1024×3 |

配置原则：**结构合理优先**；文件名与 meta 实测参数量对齐。词表统一 **65K**。用 `scripts/model_summary.py`（默认 meta）复核。

## 13. Ling-156M-A

第一版完整模型定为 **Ling-156M-A**（配置 `ling_156m.json`；原蓝图中的 Ling-100M-A 指同一档目标）。

结构：

- unified token stream。
- recent local attention。
- segment slots。
- learned retrieval gate。
- token block retrieval。
- recurrent memory。
- hybrid position encoding。
- shared recurrent Transformer trunk。
- adaptive retrieval bandwidth。
- text head。
- action head。
- image latent generation head。
- small residual-VQ image codec。
- screen/document structural tokens。
- audio/video reserved adapters。

默认配置：

- hidden size：768-1024。
- physical blocks：6-10。
- base recurrent depth：2。
- block size：512 或 1024 tokens。
- slots per block：2-8。
- recent window：4K-16K。
- retrieval top-k：4-16 blocks。
- position encoding：block-local RoPE + segment position + retrieval distance bias + modality position。

能力边界：

- 文本和结构化输出。
- 图像/屏幕理解。
- 低分辨率原生图像生成。
- 简单图像编辑。
- 工具调用。
- 屏幕动作。
- 压缩式长上下文。
- 内部 block retrieval。

## 14. 不放进 v0 的设计

v0 不包含：

- Global Workspace。
- Scratch Tokens。
- token-level arbitrary adaptive depth。
- per-step halting loop。
- 专门的 retrieve token。
- 应用层触发检索机制。
- 单一全局绝对 position embedding。
- 完整 diffusion pipeline。
- 高保真 1024+ 图片生成。
- 完整开放视频理解。
- 大规模 MoE。
- 复杂外部检索系统。
- 多轮高分辨率图像 refiner。

这些能力不作为 Ling-100M-A 的核心路径。

## 15. 关键结论

LingModel 当前模型设计定为：

```text
Unified Token Stream
  + Recent Local Attention
  + Segment Slots
  + Learned Retrieval Gate
  + Token Block Retrieval
  + Recurrent Memory
  + Shared Recurrent Trunk
  + Adaptive Retrieval Bandwidth
```

关键判断：

- 删除 Global Workspace，避免和 Recurrent Memory 重叠。
- 删除 Scratch Tokens，避免让 next-token decode 变复杂。
- Segment Slots 是内部 RAG 的索引和摘要，不替代 token 细节。
- 细节读取必须回到 token-level block attention。
- Recurrent Memory 负责流式长程状态。
- Retrieval 是模型层内 learned optional attention，不靠应用层触发。
- 不存在 retrieve token。
- 所有 token 使用同一套推理行为。
- Position Encoding 使用 block-local RoPE、segment position、retrieval distance bias 和 modality position 的混合方案。
- Adaptive Compute 体现为是否读取 retrieved blocks 以及读取多少 blocks。
- Recurrent depth 固定，不做开放式继续计算。
- 图像生成采用 AR discrete latent token，不使用 diffusion 作为 v0 主路径。
- 100M、1B、10B 共享这一结构，只扩大容量和带宽。
