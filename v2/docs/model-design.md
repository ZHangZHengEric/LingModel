# LingModel V2 模型设计

> 状态：研究线目标架构（TO-BE）。当前 `src/ling_model`、`configs/model`、`scripts/*.py` 和现有测试均归属 V2 原型。V2 不与 V1 共用 checkpoint、配置或发布名称。

## 1. V2 目标与范围

极速图片生成首先由 V1 独立完成。V2 的目标是研究自研多模态 Agent Core、原生连续状态桥和未来端到端视频 Agent。

未来目标是原生视频 Agent。它不把 Agent 的观察、记忆和意图先压缩成一段文字 prompt，再交给独立视频工具；而是让视频生成器直接读取 Agent 内部的连续状态和原始多模态证据，减少文字接口造成的信息损失。

因此，开发优先级固定为：

1. 快速、低成本的图片生成。
2. 图片编辑、参考图保持和多轮生成。
3. Agent 内部状态到图片生成器的连续桥接。
4. 从图片生成器扩展到短视频和动作条件视频。
5. 最后才扩展长视频、完整视频 Agent、音频和超长上下文。

V2 也不从第一步同时训练 1M context、音频、视频和桌面 Agent。它可以导入 V1 的只读 artifact 作为初始化，但导入后必须保存为独立 V2 checkpoint。

## 2. “端到端”的准确含义

端到端不等于“所有模态共用一个 Transformer”，也不等于“所有模块必须从第一步一起训练”。本项目用三个条件定义端到端：

- Agent 与视觉生成器之间没有必须经过自然语言的窄接口。
- 生成损失最终可以通过连续桥接层回传到产生条件状态的模块。
- 训练样本可以直接表达 `观察/历史/意图 -> 图片或视频`，而不要求先制造一条完整文字 prompt。

模块可以先独立 warmup、阶段性冻结，也可以在部署时分开调度；只要最终存在原生连续接口和联合训练阶段，它仍然是端到端系统。

文字依然重要，但它只是人机接口和一种条件，不再是 Agent 与视觉模型之间唯一的信息载体。

## 3. 总体架构决策

目标架构分为四部分：

```text
Text / Image / Video / Screen / Tool observations / Memory
                         |
                         v
                Semantic Agent Core
                         |
          +--------------+---------------+
          |                              |
          v                              v
  Semantic State Tokens S       Reference Tokens R
  意图、关系、计划、状态          外观、空间、身份、运动细节
          |                              |
          +---------------+--------------+
                          |
                          v
             Native Visual Generator
       geometry tokens + latent noise + S/R
                          |
                          v
        Efficient Image/Video Flow Backbone
                          |
                          v
             Continuous Visual Codec
                          |
                          v
                    Image / Video
```

这不是传统“LLM 调用图片工具”的结构。`S` 和 `R` 是张量接口，不需要序列化成 prompt。

### 3.1 双通道条件桥

只用少量语义 token 也可能形成新的信息瓶颈，因此桥接层必须有两条通道：

- `Semantic State Tokens S`：固定或小规模可变长度，表达目标、对象关系、场景状态、镜头、风格、约束和 Agent 决策。
- `Reference Tokens R`：可变长度，保留输入图片、屏幕、历史帧、主体身份和局部区域等高频细节。

未来视频再加入：

- `Dynamics State D`：速度、姿态、遮挡、场景几何和未完成动作。
- `Action Tokens A`：Agent、用户或环境动作，直接条件化未来帧。

生成条件写成：

```text
condition = {S, R, geometry, seed}
video condition = {S, R, D, A, geometry, time}
```

文字 caption 可以作为 `S` 的监督信号，但不能替代 `R/D/A`。

### 3.2 理解与生成不强制共用视觉编码器

视觉理解偏好紧凑、语义化表示；视觉生成需要保留纹理、颜色、文字和几何细节。两者强行使用同一个 encoder 容易产生梯度冲突。

最终选择：

- 理解侧使用 semantic vision encoder/projector，输出进入 Agent Core 的视觉语义 token。
- 生成侧使用 continuous image/video codec，输出可逆或高保真的生成 latent。
- 两侧通过对齐损失、桥接层和联合任务共享信息，不强制共享完整 encoder。
- 可共享最底层卷积 stem 或部分特征，但必须做消融后再决定。

这与 Janus 关于理解和生成需要不同视觉粒度的观察一致，也比“一个 codec 同时承担所有职责”更稳。

## 4. 图片生成主路径

图片生成采用：

```text
分层连续 Codec
  + 高压缩视觉 Latent
  + 高效 2D Flow Transformer
  + cross-attention 条件桥
  + 先训练 Base、再做 1–4 步蒸馏
```

### 4.1 Continuous Image Codec

保留连续 latent，不把离散 VQ 作为主路线。VQ 只用于消融实验。

当前 `patch_size=8, latent_dim=128` 在 512×512 图片上产生 4096 个 latent token。仅计算 latent 标量数就有 `4096×128=524288`，相对 RGB 的 `512×512×3=786432` 压缩不足，而且后续 full attention 成本很高。这不满足“极快、低成本”的首要目标。

目标 codec 改为分层卷积/残差 autoencoder：

| 配置 | 512×512 latent 网格 | 1024×1024 latent 网格 | 用途 |
| --- | ---: | ---: | --- |
| 16× 空间压缩 | 32×32 = 1024 tokens | 64×64 = 4096 tokens | 质量基线 |
| 32× 空间压缩 | 16×16 = 256 tokens | 32×32 = 1024 tokens | 速度主线 |

建议并行训练 16× 与 32× 两个小 codec，以重建质量—速度 Pareto 选择，不先凭直觉锁死。

Codec 验收不能只看 reconstruction loss，还要看：

- rFID / FID。
- LPIPS、PSNR、SSIM。
- 人脸、手、细线、小字和高频纹理重建。
- 编码/解码延迟、峰值显存和 latent token 数。

### 4.2 Efficient Image Flow Backbone

基础生成器继续使用 Rectified Flow / Flow Matching，但不沿用当前全局 quadratic attention 的简单 Spatial DiT 作为最终结构。

目标 block：

```text
latent input projection
  -> local/window 或 linear spatial mixing
  -> 少量 global attention block
  -> cross-attention(S, R)
  -> AdaLN(time, geometry, task)
  -> FFN
  -> velocity / denoised-latent prediction
```

关键规则：

- 空间 latent 在 Flow 主干中并行生成，不做逐视觉 token 自回归。
- `S/R` 通过 cross-attention 进入生成器。
- 不再让 Agent 主干先跑 `N` 个 `<pad>`/图片占位 token 来制造逐槽条件。
- 图片尺寸、宽高比、裁切和任务类型使用独立 geometry/task embedding。
- CFG 默认关闭；需要时用 guidance distillation，而不是部署时每步双分支。
- 16×/32× codec、window/linear attention 和步数必须一起做延迟评估，不能只优化其中一个。

### 4.3 Base 与 Fast Student 分离

“极快”是部署目标，不是要求第一天直接训练一步模型。

推荐两代权重：

- `Base`：8–16 步，负责稳定学习分布、保留多样性，并作为教师。
- `Fast`：从 Base 蒸馏得到的 1–4 步模型，作为默认部署版本。

一步模型训练更脆弱。先得到可靠 Base，再做 consistency / trajectory / adversarial distillation，成功率更高。最终产品默认 2–4 步；1 步作为极致速度档，只有在质量通过门槛后才启用。

### 4.4 条件不是逐像素 prompt 展开

当前实现把 prompt 后拼接 `N` 个空 token，通过 causal backbone 得到 `N` 个 hidden state，再把它们作为 flow 的逐槽条件。这个实现适合验证梯度和接口，但不是目标架构：

- Agent 主干为每个图像槽重复计算，增加延迟。
- 条件序列主要来自空 token 的位置变化，不是真正的视觉计划。
- 分辨率越高，Agent 主干和生成主干同时变贵。
- 它难以自然携带多参考图和未来视频的时序状态。

目标实现只编码一次上下文，输出 `K` 个语义状态 token；空间槽由视觉生成器内部创建。参考细节通过 `R` 直接 cross-attend，不经过文字化。

## 5. Semantic Agent Core

Agent Core 负责理解、决策、记忆和结构化输出，不负责渲染所有视觉细节。

当前代码中的这些设计可以保留为 Agent 路线：

- unified Token Stream。
- local attention。
- Segment Slots。
- Token Block Retrieval。
- Recurrent Memory。
- `block-local RoPE + segment position + retrieval distance bias + modality position`。

其中不存在 retrieve token；检索是模型内部 attention 行为。也不使用单一全局绝对 position embedding。

但这些能力不是图片生成 M0–M3 阶段的前置条件。第一版图像模型只需稳定的短/中上下文编码和原生条件桥。等图片生成跑通后，再把完整 Agent Core 接上来。

### 5.1 Agent 输出

文字、JSON、工具调用和控制信号继续使用统一 `lm_head`。不为 click、memory、state 各建一套孤立词表 head。

视觉生成由独立连续生成 head 完成。Agent 在文本流中只需要输出生成动作和少量显式配置，例如尺寸、时长、FPS；真正的视觉条件来自内部 `S/R/D/A`。

## 6. 从图片扩展到端到端视频 Agent

用户设想的方向是可实现的，但要区分两种目标：

- **创作型视频 Agent**：根据对话、参考素材、历史版本和创作意图生成/编辑视频。
- **交互型世界模型 Agent**：根据当前画面、状态和动作持续生成未来观测。

两者都不应该只依赖文字 prompt，但后者还必须显式建模动作和动力学。

### 6.1 视频扩展结构

图片模型作为单帧基础，逐步加入：

```text
Image Codec
  -> Causal / chunked Video Codec

2D Flow blocks
  -> 2D spatial blocks + temporal adapters/attention

{S, R}
  -> {S, R, D, A}

single latent grid
  -> causal latent chunks + overlap/anchor memory
```

推荐先复用图片空间权重，只新增 temporal blocks，而不是从零训练完整视频模型。

### 6.2 视频生成方式

短视频先做全时空或小 chunk Flow；更长视频使用 causal chunk generation / Diffusion Forcing：

```text
past latent chunks + current state + action
                    |
                    v
             next latent chunk
                    |
                    v
              update D / memory
```

这使模型能把历史连续状态直接传给下一段，而不是每段重新总结成 prompt。

### 6.3 Agent 与世界模型的职责

交互型系统中应保持概念清晰：

- Agent 决定目标、计划和动作。
- World/Video Model 根据历史状态和动作生成后果。
- 两者通过 `S/D/A` 联合训练和通信。

把两者做成一个完全不分职责的网络并不会自动减少信息损失，反而更难训练和评估。原生连续接口比“物理上只有一个模块”更重要。

## 7. 分阶段训练路线

| 阶段 | 训练内容 | 冻结策略 | 通过条件 |
| --- | --- | --- | --- |
| M0 | 数据、评估、延迟基线 | 无模型 | 固定质量集、速度集和目标硬件 |
| M1 | 16×/32× image codec | 单独训练 | 重建质量与解码延迟过线 |
| M2 | 256→512 Base image flow | 先冻结 codec，后小 LR 解冻 decoder | 文图对齐、构图、多样性稳定 |
| M3 | 4→2→1 步蒸馏 | Base/teacher 冻结 | Fast 达到速度目标且质量回退可控 |
| M4 | 图片编辑、参考图、局部控制 | 加 `R` 和 task/mask condition | 身份/布局/未编辑区域保持 |
| M5 | 接入 Agent `S/R` 桥并联合训练 | 先冻两端训 bridge，再联合解冻 | 直接 latent 条件优于 prompt-only 基线 |
| M6 | 视频 codec + temporal adapters | 复用图片权重 | 2–4 秒短视频稳定、少闪烁 |
| M7 | `D/A` 动作条件和 chunk rollout | 联合训练 | 动作可控、长 rollout 漂移可测 |

任何阶段不通过，都不应靠加入更多模态掩盖问题。

## 8. 参数与计算预算

本项目不再把“总参数必须约 100M”当成首要约束。低成本生成更直接取决于：

- latent token 数。
- 每步 active FLOPs。
- 采样步数。
- attention 复杂度。
- codec 解码成本。
- CFG 是否双分支。
- 目标硬件上的量化和 kernel 效率。

`ling_40m`、`ling_63m`、`ling_156m` 仍可用于结构和数据 smoke test，但不能仅因参数小就宣称图片生成成本低。

推荐先建立三档实验：

| 档位 | 用途 | 建议 |
| --- | --- | --- |
| Tiny | 跑通 codec/flow/bridge | 256px，小数据，小时级反馈 |
| Pilot | 选择 16×/32×、attention 和步数 | 256–512px，可完成系统消融 |
| Base/Fast | 真实质量—速度曲线 | Base 教师 + 蒸馏学生 |

具体参数量由目标硬件和数据规模反推，不先用名字约束结构。

## 9. 当前实现审计与迁移

| 当前实现 | 判断 | 目标改动 |
| --- | --- | --- |
| continuous latent + Rectified Flow | 保留 | 作为图片/视频生成主目标 |
| 8-step Euler、CFG 默认关闭 | 保留为 Base 起点 | 增加 1–4 步蒸馏和更好 solver |
| `patch_size=8` 单层 patch codec | 仅原型 | 改 16×/32× 分层 codec |
| Spatial DiT full self-attention | 仅原型 | window/linear + 少量 global blocks |
| prompt 后拼 `N` 个空 gen slots | 需要替换 | `K` 个 `S` + 可变长度 `R` cross-attention |
| 理解与生成共用同一 codec | 需要拆分 | semantic encoder 与 generation codec 解耦 |
| Agent 长上下文与图片同时推进 | 降低优先级 | 图片 M1–M4 先闭环，M5 再接 Agent |
| audio/video head 预留 | 保留接口 | 暂不投入主要训练预算 |
| AR discrete visual token | 只做消融 | 不作为速度主线 |

迁移顺序：先新 codec，再改 flow condition 接口，再加高效 attention，最后做蒸馏。不要同时重写所有模块，否则无法定位收益来源。

## 10. 必须建立的对照实验

### 10.1 图片速度—质量

- codec：8× / 16× / 32×。
- generator：full / window / linear attention。
- steps：16 / 8 / 4 / 2 / 1。
- CFG：off / on / distilled。
- 分辨率：256 / 512 / 1024。

统一报告：batch=1 的 cold/warm p50、p95 延迟，吞吐、峰值显存、功耗或估算成本，以及同一 checkpoint 的质量指标。

### 10.2 “端到端是否真的减少信息损失”

必须做三组 A/B：

1. `text prompt only`。
2. `Agent 自动生成的长 prompt`。
3. `S/R direct latent bridge`。

测试样本应包含多参考图、局部细节、空间关系、历史修改和难以完整语言化的运动。若第 3 组没有稳定优于第 2 组，就说明连续桥尚未学到有效信息，不能只凭结构宣称端到端成功。

## 11. 关键风险

- 32× codec 可能牺牲小字和纹理，必须保留 16× 质量基线。
- 小模型直接训练一步生成容易模糊或坍缩，因此先 Base 后蒸馏。
- `S` 太少会成为新瓶颈，`R` 太多又会拖慢生成，需要独立带宽预算。
- 理解与生成联合训练会发生梯度竞争，需要分路 encoder、loss balance 和梯度监控。
- 从随机初始化同时训练 Agent、codec、flow 和视频会使问题不可诊断，必须阶段化。
- 视频“看起来合理”不等于真实世界模型，需要动作可控、状态守恒和反事实评估。

## 12. 最终决策

LingModel 的主路线确定为：

```text
近期：
Hierarchical Continuous Image Codec (16×/32×)
  + Efficient Rectified-Flow Image Generator
  + Base 8–16 steps -> Fast 1–4 steps
  + Semantic State S / Reference R native bridge

未来：
Semantic Agent Core
  + S/R/D/A continuous interface
  + Causal Video Codec
  + Temporal Flow / Diffusion Forcing
  + action-conditioned chunk rollout
```

保留 continuous latent 和 flow，放弃把 AR discrete visual token 作为主路径；放弃让高分辨率图片槽全部通过语言主干；不要求理解和生成共享同一个视觉 encoder；不把 1M context、音频和视频作为首版图片模型的阻塞项。

## 13. 研究依据

- [Transfusion](https://arxiv.org/abs/2408.11039)：在统一多模态 Transformer 中结合文本 next-token 与连续图像 diffusion，并报告连续图像路线优于其离散视觉 token 对照的扩展表现。
- [Janus](https://arxiv.org/abs/2410.13848)：说明理解与生成需要不同视觉粒度，采用解耦视觉编码路径。
- [SANA](https://arxiv.org/abs/2410.10629)：用 32× deep-compression autoencoder 和 linear DiT 降低高分辨率生成成本。
- [Consistency Models](https://arxiv.org/abs/2303.01469) 与 [SANA-Sprint](https://arxiv.org/abs/2503.09641)：支持从多步基础模型走向 1–4 步部署模型的路线。
- [Diffusion Forcing](https://arxiv.org/abs/2407.01392)：提供连续序列的因果、可变时长生成与规划思路。
- [Genie 2](https://deepmind.google/blog/genie-2-a-large-scale-foundation-world-model/)：展示历史 latent 与动作直接条件化未来视频帧的 world-model 结构。
- [V-JEPA 2](https://ai.meta.com/research/publications/v-jepa-2-self-supervised-video-models-enable-understanding-prediction-and-planning/)：展示视频语义状态、动作条件预测与规划可以阶段化训练。
