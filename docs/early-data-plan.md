# LingModel 早期开放数据准备计划

> **落盘格式与训练加载规范**见唯一文档：[docs/data-layout.md](data-layout.md)。本文只讨论早期数据选型、规模与许可，不重复目录/字段定义。
>
> **本地存放位置**：下载的数据与 checkpoint 放在与 `Sage/`、`ling/` 同级的 `ling-data/`（见 [local-workspace.md](local-workspace.md)），不要放进代码仓库。

## 1. 目标

这份文档只讨论早期数据准备，服务两个目的：

- tokenizer warmup：训练和验证 tokenizer，覆盖文本、代码、结构化格式、多语种、多模态特殊 token。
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

Tokenizer 要先覆盖模型未来会看到的所有格式，而不是只覆盖普通网页文本。

### 3.1 通用文本

推荐来源：

- FineWeb / FineWeb-Edu：高质量英文网页文本，适合 tokenizer 和英文基础文本。
- Dolma：包含网页、论文、代码、书籍、百科等多源英文语料，适合多域 tokenizer 验证。
- RedPajama / SlimPajama：适合复现常见 LLM mixture 的 tokenizer 统计。
- OSCAR / mOSCAR：多语种网页数据，适合中文以外的 tokenizer 覆盖。

早期使用方式：

- 不直接全量下载。
- 先采样小规模 shard。
- 统计字符覆盖率、token/char ratio、中文切分、英文切分、数字和符号切分。
- 对网页噪声、乱码、重复文本单独打标。

### 3.2 中文和中英混合

早期必须单独准备中文数据，否则 tokenizer 容易偏英文。

建议收集：

- 中文网页文本。
- 中文百科/知识文本。
- 中文问答/论坛风格文本。
- 中英混合技术文档。
- 中文代码注释和 README。
- 中文 JSON/YAML/Markdown 文档。

开源来源可以从 OSCAR/mOSCAR 的中文部分开始，再补充许可清楚的中文百科、公开文档和代码仓库文本。

重点指标：

- 中文 token/char ratio。
- 中英文混排切分。
- 标点和全角符号处理。
- Markdown 标题、列表、表格。
- 中文路径、文件名、日志。

### 3.3 代码

推荐来源：

- The Stack / The Stack v2。
- StarCoderData。
- 许可清楚的 GitHub permissive subset。

优先语言：

- Python。
- TypeScript / JavaScript。
- Dart。
- Rust。
- Go。
- Shell。
- Markdown。
- JSON/YAML/TOML。

为什么代码很重要：

- Agent 需要读写文件。
- 工具调用参数通常是 JSON。
- 训练 action grammar 需要结构化格式。
- tokenizer 要对缩进、括号、路径、日志、diff 友好。

Tokenizer 验证要看：

- 平均 tokens per line。
- indentation 是否碎。
- JSON key/value 是否过碎。
- 文件路径是否过碎。
- diff patch 是否可读。

### 3.4 数学和结构化文本

推荐来源：

- OpenWebMath。
- arXiv / LaTeX 风格公开文本。
- 表格、Markdown、CSV、HTML、XML、YAML、TOML。

用途：

- 验证符号、公式、数字、单位、表格。
- 验证 long-context 里的引用和结构。
- 验证 tokenizer 是否破坏 LaTeX。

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

先收这些小样本：

- FineWeb-Edu 或 FineWeb 小 shard。
- Dolma 小 shard。
- OSCAR/mOSCAR 中文小 shard。
- The Stack v2 或 permissive code 小 shard。
- OpenWebMath 小 shard。
- COCO Captions。
- PubLayNet 或 DocLayNet 小样本。
- Common Voice 小语种/中英样本。
- MiniWoB++ 或 Mind2Web 小样本。
- 自建 synthetic tool traces。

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

- 字符覆盖率。
- unknown/special token 比例。
- token/char ratio。
- 中文切分。
- 代码切分。
- JSON/YAML/Markdown 切分。
- 数字、单位、路径、URL。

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

Tokenizer warmup mixture：

| 类别 | 比例 |
| --- | --- |
| 中文文本 | 25% |
| 英文文本 | 25% |
| 代码 | 20% |
| 数学/LaTeX | 10% |
| JSON/YAML/Markdown/HTML | 10% |
| 多语种非中英 | 5% |
| Agent/tool/schema 特殊格式 | 5% |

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

1. tokenizer 覆盖文本、代码、中文、结构化格式。
2. image codec 能重建。
3. image tokens 能输入和输出。
4. document/screen tokens 能表达 layout。
5. action head 能生成合法工具和 UI 操作。
6. workspace 和 compressed memory 能在长上下文里发挥作用。
7. 所有数据都有 manifest、license 和 preprocessing 版本。

等这些预验证通过，再扩大到正式预训练 mixture。
