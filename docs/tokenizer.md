# LingModel 文本 Tokenizer 建议

本文是词表与 tokenizer 训练的权威说明。实现见 `scripts/train_tokenizer.py`、`scripts/check_tokenizer.py`。

**目标：** 训一个**多语言** ByteLevel BPE（中英为主、覆盖主要语种与脚本），服务 Ling 多模态 Agent；词表冻结后再开预训练。

数据下载与混合的**可执行清单**见下文 §4；早期数据总览见 [early-data-plan.md](early-data-plan.md)（tokenizer 细节以本文为准）。

---

## 1. 推荐方案（默认）

| 项 | 选择 | 原因 |
|---|---|---|
| 模型 | **ByteLevel BPE** | 任意 Unicode（多语 / emoji / 符号）经 UTF-8 字节覆盖，无 UNK |
| 归一化 | **NFC** | 同一字符不同码点写法统一；比 NFKC 更少破坏语义 |
| 数字 | **逐位切分** `--digit-mode individual` | 避免词表被 `11` / `111` / `2024` 占满 |
| 词表规模 | **默认 65K（65536）**；多语加强可选 **100K–128K** | 见下文；当前全部 `configs/model/*.json` 统一 65K |
| Special | 训练前写入多模态 / Agent 标记 | 必须保持单 token，冻结后勿改 id |
| 语料原则 | **按语种配额采样** | 禁止各语 concat 后随机抽（大语种会淹没小语种） |

**主流词表对照（供选型）**

| 模型 | 词表约 |
|---|---:|
| Llama 2 / 早期 Mistral | 32K |
| **本项目默认** | **65K** |
| Llama 3.x / Mistral Tekken | 128K |
| Qwen2.5 / Qwen3 | ~152K |
| GPT-4o | ~200K |
| Gemma 2/3 | 256K+ |

对 Ling（百兆～数 B、**多语 + 代码 + Agent**）：

| 规模 | 适用 |
|---|---|
| 32K | 极紧凑 / 纯英文 smoke |
| **65K（默认，全配置统一）** | 先跑通；ByteLevel 兜底无 UNK，小语种 fertility 一般 |
| **100K–128K** | **认真做多语言 fertility** 时推荐；需同步改全部 model config 的 `vocab_size` |
| ≥150K | 大模型多语为主；百兆级 embedding 税过重 |

```bash
PYTHONPATH=src python scripts/train_tokenizer.py \
  --input data/corpus/tokenizer_mix.jsonl \
  --output-dir outputs/tokenizer-ling-v0 \
  --vocab-size 65536 \
  --digit-mode individual \
  --normalization nfc

PYTHONPATH=src python scripts/check_tokenizer.py \
  --tokenizer outputs/tokenizer-ling-v0
```

训练产物：

- `tokenizer.json` / HF 包装文件
- `tokenizer_meta.json` — 训练超参（可复现）
- `tokenizer_report.json` — fertility / 数字策略 / special 检查

---

## 2. 数字：为什么要拆

朴素 BPE 会从语料里学出大量数字 merge，例如：

```text
"1", "11", "111", "2024", "2025", ...
```

数字组合近乎无穷，**性价比极低**，还会挤占多语词根、代码标识符的名额。

**逐位切分**后：

```text
"11"   → 2 tokens
"123"  → 3 tokens
"2026" → 4 tokens
```

模型用位置与上下文学习数值，而不是背数字串。这与 LLaMA 系常见 digit 策略一致。

可选：

| `--digit-mode` | 行为 | 何时用 |
|---|---|---|
| `individual`（默认） | 每位一 token | 正式训练 |
| `grouped` | `123` 整段一切，再 BPE | 消融 |
| `none` | 纯 ByteLevel BPE | 对比实验 |

---

## 3. Emoji 与符号

**不要**把成千上万 emoji 做成 special token。

- ByteLevel 已覆盖全部 UTF-8 字节；emoji 是多字节序列。
- 语料里高频 emoji 会自然合成较短 merge；低频保持字节拼即可。
- 符号（`≠`、`∈`、路径、URL、JSON 括号）同理，靠字节 + BPE 频率即可。

检查：

```bash
PYTHONPATH=src python scripts/check_tokenizer.py \
  --tokenizer outputs/tokenizer-ling-v0 \
  --extra-text "完成✅ 🚀"
```

看 `encode_😀` 的 piece 数是否合理（通常数个字节 token，不是 UNK）。

---

## 4. 多语言语料：下载清单与混合（可执行）

正式 tokenizer **以多语言为目标**。主语料是 FineWeb-2（1000+ 语种），中英高质量集作加权，再加代码 / 数学 / 结构化 / Agent。

目标规模：混合后约 **40–100GB 纯文本** → 训 65K（或日后升 128K）。

### 4.1 必下数据集

| # | 用途 | Hugging Face 数据集 | 具体下什么 | 建议用量 |
|---|---|---|---|---|
| 1 | **多语主分布** | [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | 按 §4.3 Tier A/B/C **分语种限量** streaming 导出；**勿全量** | 合计 **30–80GB** |
| 2 | 多语百科 | [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) | `20231101.{en,zh,ja,ko,ru,de,fr,es,ar,hi,pt,it,vi,th,id,tr,...}` | 各语 config 尽量全下 |
| 3 | 高质量英文 | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | config：`sample-10BT` | **5–10GB**（可再 subsample） |
| 4 | 高质量中文 | [`opencsg/chinese-fineweb-edu-v2`](https://huggingface.co/datasets/opencsg/chinese-fineweb-edu-v2) | streaming 抽；**不要用 V2.2 当主语料**（V2.2 偏 SFT QA） | **5–10GB** |
| 5 | 代码 | [`bigcode/starcoderdata`](https://huggingface.co/datasets/bigcode/starcoderdata) | `python` / `javascript` / `typescript` / `markdown` / `json` / `go` / `rust` / `shell`（可选 java/c/cpp） | **5–10GB**；需 HF 登录并接受 The Stack 条款 |
| 6 | 数学 / LaTeX | [`open-web-math/open-web-math`](https://huggingface.co/datasets/open-web-math/open-web-math) | `train` 抽样 | **2–4GB** |
| 7 | 结构化 + Agent | **自建** | JSON/YAML/Markdown/HTML + 含 Ling special 的对话 | **0.5–2GB** |

### 4.2 强烈建议补充

| # | 数据集 | 下什么 | 说明 |
|---|---|---|---|
| 8 | [`uonlp/CulturaX`](https://huggingface.co/datasets/uonlp/CulturaX) | 对 FineWeb-2 覆盖不足的语种补抽 | 167 语；补充源，不作唯一源 |
| 9 | Wikipedia 长尾 | `bn` / `ta` / `te` / `fa` / `he` / `sw` 等 | 补非主流脚本 |
| 10 | OpenCSG Cosmopedia-zh（若可用） | 1–3GB | 中文教科书体 |

### 4.3 FineWeb-2 语种配额

用：

```python
load_dataset("HuggingFaceFW/fineweb-2", name="<subset>", split="train", streaming=True)
```

subset 名以 [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) / [GitHub 全表](https://github.com/huggingface/fineweb-2) 为准；下载前先试 `name`。

**Tier A — 主力（每语约 50k–200k 文档）**

| subset（示例） | 语言 |
|---|---|
| `eng_Latn` | 英语（可少抽，因有 FineWeb-Edu） |
| `cmn_Hani` | 中文 |
| `jpn_Jpan` | 日语 |
| `kor_Hang` | 韩语 |
| `rus_Cyrl` | 俄语 |
| `deu_Latn` | 德语 |
| `fra_Latn` | 法语 |
| `spa_Latn` | 西班牙语 |
| `por_Latn` | 葡萄牙语 |
| `ita_Latn` | 意大利语 |
| `arb_Arab` / `ara_Arab` | 阿拉伯语（以 Hub 实际名为准） |
| `hin_Deva` | 印地语 |
| `vie_Latn` | 越南语 |
| `tha_Thai` | 泰语 |
| `ind_Latn` | 印尼语 |
| `tur_Latn` | 土耳其语 |

**Tier B — 区域重要（每语约 20k–80k）**

示例：`ukr_Cyrl` `pol_Latn` `nld_Latn` `swe_Latn` `ron_Latn` `ces_Latn` `ell_Grek` `heb_Hebr` `fas_Arab` `ben_Beng` `tam_Taml` `tel_Telu` `mar_Deva` `urd_Arab` `msa_Latn` `tgl_Latn` `swa_Latn` `cat_Latn` `hun_Latn` `fin_Latn` `dan_Latn` …

**Tier C — 长尾脚本（每语约 5k–20k，约 30–80 语）**

优先覆盖不同文字：西里尔、阿拉伯、天城文、孟加拉、泰米尔、泰文、格鲁吉亚、亚美尼亚、埃塞俄比亚等。目的是让 BPE 见到多样字节序列，不是堆 token 数。

### 4.4 混合比例（Tokenizer mixture）

| 类别 | 比例 | 来源 |
|---|---:|---|
| 多语网页（FineWeb-2 配额采样） | **45%** | Tier A/B/C |
| 高质量中文 | **12%** | chinese-fineweb-edu-v2 |
| 高质量英文 | **12%** | fineweb-edu |
| 多语 Wikipedia | **8%** | wikimedia/wikipedia |
| 代码 | **12%** | starcoderdata |
| 数学 | **5%** | OpenWebMath |
| 结构化 + Agent | **6%** | 自建 |

FineWeb-2 内部再用 **语种温度采样**（建议 temperature 0.3–0.7），避免俄/德/西等挤掉小语种。

### 4.5 不要全量下载

| 数据集 | 原因 |
|---|---|
| FineWeb / FineWeb-Edu / FineWeb-2 **全量** | TB 级；对 BPE 边际收益低 |
| FineWeb-2 单语全量（如 `cmn_Hani` / `rus_Cyrl`） | 单语即可 TB 级磁盘 |
| CulturaX / mC4 全量 | 体积过大 |
| `bigcode/the-stack-v2-train-smol-ids` | 仅 SWHID，正文需 Software Heritage，门槛高 |
| `opencsg/Fineweb-Edu-Chinese-V2.2` 当主网页语料 | 定位偏 SFT QA |
| LAION / 图视频全量 | 与文本 tokenizer 无关 |

### 4.6 下载命令示例

```bash
huggingface-cli login
# 浏览器 Accept：https://huggingface.co/datasets/bigcode/starcoderdata

# 英文 FineWeb-Edu 10BT sample
hf download HuggingFaceFW/fineweb-edu \
  --repo-type dataset \
  --include "sample/10BT/*" \
  --local-dir data/raw/fineweb-edu-10bt

# 维基（示例：中英日韩）
hf download wikimedia/wikipedia \
  --repo-type dataset \
  --include "20231101.zh/*" "20231101.en/*" "20231101.ja/*" "20231101.ko/*" \
  --local-dir data/raw/wikipedia

# 数学
hf download open-web-math/open-web-math \
  --repo-type dataset \
  --local-dir data/raw/openwebmath

# 代码（按语言）
for lang in python javascript typescript markdown json go rust shell; do
  hf download bigcode/starcoderdata \
    --repo-type dataset \
    --include "${lang}/*" \
    --local-dir data/raw/starcoderdata
done
```

FineWeb-2 / 中文 v2 建议 **streaming 限量导出**（避免一次拉 TB）：

```python
from datasets import load_dataset
import json

def export(name, config, out_path, max_docs=80_000, text_key="text"):
    ds = load_dataset(name, name=config, split="train", streaming=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            t = row.get(text_key) or row.get("content") or ""
            if not t.strip():
                continue
            f.write(json.dumps({"text": t, "source": f"{name}:{config}"}, ensure_ascii=False) + "\n")
            n += 1
            if n >= max_docs:
                break
    print(out_path, n)

# 中文高质量
export("opencsg/chinese-fineweb-edu-v2", "default", "data/corpus/zh_fineweb.jsonl", 300_000)

# FineWeb-2 Tier A 示例
for cfg in ["jpn_Jpan", "kor_Hang", "deu_Latn", "fra_Latn", "spa_Latn", "rus_Cyrl"]:
    export("HuggingFaceFW/fineweb-2", cfg, f"data/corpus/fw2_{cfg}.jsonl", 80_000)
```

全部转成 JSONL（至少含 `"text"`）后，按 §4.4 比例重采样为 `data/corpus/tokenizer_mix.jsonl`，再跑 `train_tokenizer.py`。

### 4.7 最小可执行包（磁盘紧时）

1. FineWeb-2：Tier A 各 ~80k 篇 + Tier B 各 ~30k + Tier C 约 40 语各 ~10k  
2. Wikipedia：至少 `en/zh/ja/ko/ru/de/fr/es/ar/hi`  
3. FineWeb-Edu `sample-10BT`（可再 subsample）  
4. chinese-fineweb-edu-v2 约 8GB  
5. starcoderdata 核心语言  
6. OpenWebMath 约 3GB  
7. 自建 Agent/JSON  

### 4.8 执行顺序（按此推进）

1. 确认 vocab：先 **65K** 对齐现有 config，或多语加强改 **128K**（并改全部 model config）。  
2. 登录 HF，Accept starcoderdata。  
3. 下载 §4.1 必下集；FineWeb-2 / 中文按配额 streaming 导出。  
4. 自建 structured + special 语料。  
5. 按 §4.4 混合 → `tokenizer_mix.jsonl`。  
6. `train_tokenizer.py` → `check_tokenizer.py`（含多语 probe）。  
7. 冻结版本号，写入实验记录；再开模型预训练。

---

## 5. 语料阶段与原则（摘要）

| 阶段 | 语料 | vocab |
|---|---|---|
| Smoke | `examples/mm_data` 即可 | 512–2K |
| Tokenizer warmup | §4 多语配额 + 代码 + schema | 32K–65K |
| 正式冻结 | §4 完整清单；多语 fertility 不够则升 128K 重训 | **65K 或 128K** |

原则：

1. **多语按配额**，脚本体系（拉丁 / 西里尔 / 汉字 / 假名汉字 / 韩文 / 阿拉伯 / 天城文 / 泰文等）都要有样本。  
2. 中英用高质量子集加权，避免只靠噪音网页。  
3. **代码单独掺**（缩进、路径、diff）。  
4. 含多模态 special 的对话要进语料。  
5. 训完用 `check_tokenizer.py`：数字拆分、special 无 missing、多语 fertility。  
6. **冻结版本**：写入训练 manifest；改词表必须重训 embedding。

---

## 6. Special token 族（已预留）

见 `scripts/train_tokenizer.py` 中 `SPECIAL_TOKENS`：

- Role：`user` / `assistant` / `system` / `tool` / …
- 理解：`image_start/end`、`audio_*`、`video_*`
- 生成：`image_gen_*`、`audio_gen_*`、…
- Agent / memory：`tool_call`、`memory_read`、…

新增 special 只能 **追加到词表末尾** 并 `resize_token_embeddings`；不要插入中间改 id。

---

## 7. 与模型配置对齐

| 配置 | `vocab_size` |
|---|---|
| `ling_40m` / `63m` / `156m` / `1b` / `8b` | **65536**（当前统一） |

若升到 128K：必须同步改全部 model config，并 `resize_token_embeddings`。  
`train.py` 会用 `max(len(tokenizer), config.vocab_size)`；正式跑前应让二者一致。

---

## 8. 常见误区

| 误区 | 建议 |
|---|---|
| 只下中英，声称多语 tokenizer | 必须以 FineWeb-2 配额采多样脚本 |
| 各语 concat 后随机抽 | 大语种淹没小语种；用分语种配额 |
| 全量 FineWeb-2 | 磁盘爆炸；限量分语种导出 |
| 给每个 emoji 加 special | 用 ByteLevel，靠语料频率 |
| 追求「数字也是单 token」 | 浪费词表；用 individual digits |
| 用 NFKC 强行归一 | 可能合并不该合并的字符；默认 NFC |
| 小语料训 65K/128K | 词表学不满；正式换大语料重训 |
| 训练中途改 special id | 旧 checkpoint 错位；必须冻结 |

---

## 9. 验收清单

- [ ] `tokenizer_report.json` 中 `digit_policy.individual_ok == true`
- [ ] `missing_specials == []`
- [ ] 中 / 英 / 代码 / emoji probe `roundtrip` 可接受
- [ ] 多语 probe：日 / 韩 / 俄 / 德 / 法 / 西 / 阿 / 印地 / 泰 等 fertility 可接受（不过分碎成纯字节）
- [ ] `check_tokenizer.py` 对 `11` 打印 `digit-friendly`
- [ ] 词表版本写入实验记录，与预训练 run 绑定
