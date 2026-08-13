# LingModel 早期开放数据准备计划

> **落盘格式与训练加载规范**见唯一文档：[docs/data-layout.md](data-layout.md)。本文只讨论早期数据选型、规模与许可，不重复目录/字段定义。

## 1. 目标

这份文档只讨论早期数据准备，服务两个目的：

- tokenizer warmup：训练和验证**多语言** tokenizer（见 [tokenizer.md](tokenizer.md)），覆盖多语、代码、结构化格式、多模态特殊 token。
- 模型结构预验证：用小规模、可控、可复现的数据验证 LingModel 的核心结构是否能跑通。

它不是最终大规模预训练数据配方，也不讨论私有数据、合成数据生产线或商业数据采购。

早期数据不追求最大规模，优先级是：

- 许可清楚。
- 可下载、可复现。
- 格式多样。
- 方便切小样本。
- 适合验证模型结构。
- 能尽早暴露 tokenizer、codec、长上下文、Agent action 和多模态接口的问题。

## 2. 早期数据分层

建议分三层准备。

### 2.1 Tier 0: Smoke 数据

用途：

- 单机跑通 tokenizer。
- 单机跑通 dataloader。
- 训练 5M-20M tiny model。
- 验证 loss 能下降。
- 验证 checkpoint、推理、生成和特殊 token 格式。

规模建议：

- 文本：100MB-2GB。
- 代码：100MB-1GB。
- 图文：1K-20K pairs。
- 文档/屏幕：1K-10K pages/screens。
- 音频：10-100 hours。

### 2.2 Tier 1: 结构预验证数据

用途：

- 训练 20M/50M pilot。
- 验证 Token Stream + Latent Workspace。
- 验证 image codec。
- 验证 Agent action head。
- 验证 compressed memory。
- 验证 8K-32K context。

规模建议：

- 文本：10GB-100GB。
- 代码：5GB-50GB。
- 图文：100K-2M pairs。
- 文档/屏幕：50K-500K pages/screens。
- 音频：100-1000 hours。
- Agent traces：10K-100K action episodes。

### 2.3 Tier 2: 小规模端到端联调数据

用途：

- 训练 Ling-100M-A 的早期版本。
- 验证多任务 mixture。
- 验证图像输入、图像生成、工具调用、长上下文是否能共同训练。

规模建议：

- 总 token 预算先控制在 10B-100B 级别。
- 不追求一次性吃完整数据集。
- 每类数据保留可审计 manifest。
- 每个样本记录来源、许可、处理版本和格式版本。

## 3. Tokenizer Warmup 数据

Tokenizer 要先覆盖模型未来会看到的所有格式，且以**多语言**为目标（不仅中英）。

> **权威可执行清单（数据集 ID、语种配额、混合比例、下载命令、验收）以 [tokenizer.md §4](tokenizer.md) 为准。** 本节只保留目标与分层摘要，避免两处漂移。

### 3.1 目标

- 多语 ByteLevel BPE：FineWeb-2 分语种配额 + 中英高质量加权 + Wikipedia 多语。
- 覆盖主要脚本：拉丁 / 西里尔 / 汉字 / 日文 / 韩文 / 阿拉伯 / 天城文 / 泰文等。
- 代码、数学/LaTeX、JSON/YAML、Agent special 格式进入语料。
- 不直接全量下载 TB 级网页；streaming / 限量导出。

### 3.2 必下数据集（摘要）

| 用途 | 数据集 |
|---|---|
| 多语主分布 | `HuggingFaceFW/fineweb-2`（Tier A/B/C 限量） |
| 多语百科 | `wikimedia/wikipedia` 多语 config |
| 高质量英文 | `HuggingFaceFW/fineweb-edu` → `sample-10BT` |
| 高质量中文 | `opencsg/chinese-fineweb-edu-v2` |
| 代码 | `bigcode/starcoderdata`（按语言目录） |
| 数学 | `open-web-math/open-web-math` |
| 结构化 + Agent | 自建 JSON/schema + Ling special |

补充（可选）：`uonlp/CulturaX` 补长尾语；勿全量。

### 3.3 代码 / 数学 / 结构化（仍重要）

代码优先：Python、TypeScript/JavaScript、Rust、Go、Shell、Markdown、JSON/YAML。

验证：tokens per line、缩进是否过碎、JSON/路径/diff 是否可读、LaTeX 是否被破坏。

### 3.4 重点指标

- 各语种 fertility（中日韩、俄德法西、阿/印地/泰等 probe）。
- 数字逐位切分、special 无 missing。
- 字符/脚本覆盖；乱码与重复单独打标。

## 4. 多模态结构预验证数据

### 4.1 图像理解

推荐来源：

- COCO Captions：小而干净，适合图像输入和 caption 对齐 smoke test。
- Visual Genome：适合对象、关系、区域描述。
- Open Images：适合多类别视觉 grounding。
- DataComp：适合较大规模图文 pair 筛选实验。

早期目标：

- image encoder 能输出稳定 tokens。
- 图像 token 能进入 Token Stream。
- Workspace 能吸收图像全局语义。
- 简单 image QA/caption loss 能下降。

### 4.2 原生图像生成

图像生成早期不要直接追求开放域高美学图片。

建议收集：

- COCO / Visual Genome 的图文 pair，用于 text-to-image latent smoke test。
- 简单图标、形状、UI component、diagram 数据。
- 低分辨率公开图片，用于 image codec reconstruction。
- paired edit 数据，如果许可清楚，用于局部编辑预验证。

不建议早期直接使用未筛选 LAION 全量数据。LAION-5B 规模大，但隐私、安全、版权和内容清洗成本都高。早期最多把它当作研究参考或经过严格过滤的小样本候选，不应作为默认下载目标。

早期目标：

- image codec 能重建 128/256 图片。
- discrete visual tokens 分布稳定。
- 文本能条件生成低分辨率 latent。
- image generation head 能输出合法 visual token 序列。
- decoder 能从生成 token 得到非空、非坍塌图片。

### 4.3 文档和版面

推荐来源：

- PubLayNet：科学文档 layout。
- DocLayNet：更多样的文档 layout。
- DocVQA：文档图片问答。
- ChartQA：图表问答。

用途：

- 验证 document/screen structural tokens。
- 验证 OCR + layout + image 混合输入。
- 验证 bounding box 和 page/region position。
- 验证文档 QA 是否能读结构，而不是只读纯文本。

早期目标：

- 页面 token 化。
- layout box 序列化。
- OCR token 对齐。
- document image + question -> answer。
- table/chart 简单读取。

### 4.4 屏幕和 UI

推荐来源：

- RICO：移动 UI 结构和截图。
- MiniWoB++：网页操作小任务。
- Mind2Web：真实网页任务和动作轨迹。
- WebArena：可复现网页 Agent 环境和任务。

用途：

- 验证 screen tokens。
- 验证 clickable region。
- 验证 coordinate/action head。
- 验证 observation -> action -> observation 序列。

早期目标：

- screenshot + UI tree 共同进入模型。
- 模型能输出 click/type/scroll 等 action tokens。
- action grammar 合法。
- 能在短任务中读观察结果继续行动。

## 5. 音频和视频预验证数据

### 5.1 音频

推荐来源：

- Common Voice：多语种语音，许可友好，适合 multilingual speech smoke test。
- LibriSpeech / LibriTTS：英文朗读语音，适合 speech/text alignment。
- AudioSet：音频事件标签，适合非语音声音理解，但许可和下载方式要单独核对。

早期目标：

- log-mel patch tokenizer 能跑通。
- audio tokens 能进入 Token Stream。
- 简单 speech-to-text loss 能下降。
- audio summary 能写入 Workspace。
- 非语音事件能被粗粒度识别。

### 5.2 视频

早期视频只做结构预留和极小规模验证。

建议来源：

- 短视频 QA 数据。
- UI/screen recording。
- 简单 action recognition 数据。
- 自己生成的小型屏幕操作录像。

早期目标：

- frame sampler。
- temporal position token。
- video segment summary。
- frame tokens 写入 Workspace。
- 简单 “前后变化” 问答。

## 6. Agent 和工具调用数据

Agent 数据早期不应依赖大规模真实人工轨迹。先用开源 benchmark 和合成环境验证结构。

推荐来源：

- Mind2Web：网页任务和 action sequence。
- WebArena：可复现网页任务环境。
- MiniWoB++：小型网页操作任务。
- ToolBench：工具调用格式和工具选择任务，可作为格式参考。
- 自建 synthetic tool traces：最适合早期验证 action grammar。

需要覆盖：

- direct answer。
- tool call。
- tool result。
- failed tool recovery。
- click/type/scroll。
- file read/write。
- memory read/write。
- image generation action。
- final response。

早期目标：

- action head 输出合法 JSON/action。
- tool schema token 不崩。
- tool result 后能继续生成。
- failed result 后能恢复。
- final answer 不提前完成。

## 7. 长上下文预验证数据

1M context 不应一开始使用真实超长文档硬训。先准备可控任务。

需要收集或生成：

- 长文档。
- 多文件代码仓库。
- 工具日志。
- 长对话。
- 文档 + 表格 + 图片混合输入。
- 多段落 needle-in-haystack。
- 多位置 multi-needle。
- 新旧上下文冲突样本。

开源来源：

- 代码仓库样本：The Stack / permissive GitHub repos。
- 长网页/文档：FineWeb、Dolma、OSCAR 子集。
- 数学/论文：OpenWebMath、arXiv 风格文本。
- 文档图片：DocLayNet、PubLayNet、DocVQA。

早期目标：

- 8K、32K、128K 分阶段验证。
- compressed memory tokens 能保留关键信息。
- Workspace 能跨 segment 使用。
- 模型不只记最近窗口。

## 8. 建议的早期收集清单

### 8.1 第一周最小清单

先收这些（tokenizer 细节见 [tokenizer.md §4.7](tokenizer.md)）：

- FineWeb-2：Tier A 主力语种各限量抽 + 少量 Tier B/C。
- FineWeb-Edu `sample-10BT`（可再 subsample）。
- chinese-fineweb-edu-v2 限量抽。
- Wikipedia：至少 en/zh/ja/ko/ru/de/fr/es/ar/hi。
- starcoderdata 核心语言小 shard。
- OpenWebMath 小 shard。
- 自建 synthetic tool traces / JSON schema。
- （多模态预验证另开）COCO Captions、PubLayNet/DocLayNet、Common Voice、MiniWoB++/Mind2Web 小样本。

### 8.2 第一个月结构预验证清单

扩展到：

- 10GB-100GB 文本 mixture。
- 5GB-50GB code mixture。
- 100K+ image-text pairs。
- 50K+ document pages。
- 100h+ audio。
- 10K+ Agent episodes。
- 8K/32K long-context synthetic tasks。
- image codec reconstruction set。

### 8.3 不建议早期投入的东西

暂缓：

- FineWeb / FineWeb-2 / CulturaX **全量**（用分语种限量导出，见 tokenizer.md §4.5）。
- 全量 LAION。
- 超大视频数据。
- 大规模未清洗网页。
- 版权和许可不清楚的书籍/论坛。
- 私人聊天数据。
- 没有 manifest 的混合数据包。

原因：

- 早期目标是结构预验证，不是堆规模。
- 噪声会掩盖结构问题。
- 许可和安全问题会拖慢项目。
- 大数据下载、清洗、存储会过早消耗精力。

## 9. 数据格式要求

所有数据进入训练前都要转成统一 manifest。

每条样本至少包含：

```json
{
  "id": "...",
  "source": "...",
  "license": "...",
  "modality": ["text", "image"],
  "task_type": "tokenizer_warmup",
  "path": "...",
  "metadata": {},
  "format_version": "ling-data-v0"
}
```

统一格式：

- JSONL manifest。
- 本地相对路径。
- content hash。
- source URL。
- license。
- split。
- preprocessing version。
- language。
- modality。
- task type。

## 10. 数据质量检查

Tokenizer warmup 检查：

- 多语脚本覆盖与各语 fertility（中日韩、俄德法西、阿/印地/泰等）。
- unknown/special token 比例；special 无 missing。
- token/char（或 token/word）ratio。
- 代码 / JSON/YAML/Markdown 切分。
- 数字逐位切分、单位、路径、URL。

多模态检查：

- 图片能否打开。
- 分辨率分布。
- caption 长度。
- OCR 质量。
- layout box 合法性。
- audio duration。
- sample rate。
- video fps。
- action JSON 合法性。

安全和许可检查：

- license 是否明确。
- PII 粗筛。
- NSFW/CSAM 风险筛查。
- 数据集撤回/访问限制检查。
- robots/terms 风险记录。
- blacklist source domain。

## 11. 早期 mixture 建议

Tokenizer warmup mixture（多语言；与 [tokenizer.md §4.4](tokenizer.md) 一致）：

| 类别 | 比例 |
| --- | --- |
| 多语网页（FineWeb-2 配额） | 45% |
| 高质量中文 | 12% |
| 高质量英文 | 12% |
| 多语 Wikipedia | 8% |
| 代码 | 12% |
| 数学/LaTeX | 5% |
| 结构化 + Agent/schema | 6% |

结构预验证 mixture：

| 类别 | 比例 |
| --- | --- |
| text/code continuation | 35% |
| structured format | 10% |
| image understanding | 15% |
| image reconstruction/generation | 15% |
| document/screen | 10% |
| audio/video smoke | 5% |
| Agent/tool traces | 10% |

这些比例不是最终配方，只是为了早期尽快暴露结构问题。

## 12. 结论

早期数据准备的核心不是“越多越好”，而是“每类结构都有最小验证集”。

优先级：

1. tokenizer 覆盖多语、代码、中英高质量、结构化格式（见 tokenizer.md）。
2. image codec 能重建。
3. image tokens 能输入和输出。
4. document/screen tokens 能表达 layout。
5. action head 能生成合法工具和 UI 操作。
6. workspace 和 compressed memory 能在长上下文里发挥作用。
7. 所有数据都有 manifest、license 和 preprocessing 版本。

等这些预验证通过，再扩大到正式预训练 mixture。
