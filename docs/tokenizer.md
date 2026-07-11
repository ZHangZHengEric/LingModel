# LingModel 文本 Tokenizer 建议

本文是词表与 tokenizer 训练的权威说明。实现见 `scripts/train_tokenizer.py`、`scripts/check_tokenizer.py`。

---

## 1. 推荐方案（默认）

| 项 | 选择 | 原因 |
|---|---|---|
| 模型 | **ByteLevel BPE** | 任意 Unicode（中文 / emoji / 符号）经 UTF-8 字节覆盖，无 UNK |
| 归一化 | **NFC** | 同一字符不同码点写法统一；比 NFKC 更少破坏语义 |
| 数字 | **逐位切分** `--digit-mode individual` | 避免词表被 `11` / `111` / `2024` 占满 |
| 词表规模 | **默认 65K（65536）**；合理区间约 **32K–128K** | 见下文「主流对照」；本项目统一 65K |
| Special | 训练前写入多模态 / Agent 标记 | 必须保持单 token，冻结后勿改 id |

**主流词表对照（供选型）**

| 模型 | 词表约 |
|---|---:|
| Llama 2 / 早期 Mistral | 32K |
| **本项目推荐** | **65K** |
| Llama 3.x / Mistral Tekken | 128K |
| Qwen2.5 / Qwen3 | ~152K |
| GPT-4o | ~200K |
| Gemma 2/3 | 256K+ |

对 Ling 这种 **百兆～数 B、中英+代码+Agent** 的模型：65K 是性价比甜点——比 32K/48K 更吃得下中文与代码子词，又远小于 128K+ 的 embedding 税（小模型上 V×H 占比很高）。更大词表（128K）留给确认 fertility 不够、且 backbone ≥1B 时再升。

| 规模 | 适用 |
|---|---|
| 32K | 极紧凑 / 纯英文 smoke |
| **65K（默认，全配置统一）** | 中英、代码、多模态 special 后的主路径 |
| 128K | 强多语 / 与 Llama3 生态对齐时再考虑 |
| ≥150K | 大模型多语为主；百兆级不划算 |

```bash
PYTHONPATH=src python scripts/train_tokenizer.py \
  --input data/corpus/*.jsonl \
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

数字组合近乎无穷，**性价比极低**，还会挤占中文词、代码标识符、英文词根的名额。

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

## 4. 语料与规模建议

| 阶段 | 语料 | vocab |
|---|---|---|
| Smoke | `examples/mm_data` 即可 | 512–2K |
| Tokenizer warmup | 中英网页 + 代码 + 少量 JSON/工具 schema | 32K–48K |
| 正式冻结 | 再加中文高质量、数学/LaTeX、Agent 轨迹 | 48K–65K |

原则：

1. **中英都要有**，否则中文 fertility 差（每字多 token）。
2. **代码单独掺**（缩进、路径、diff），否则标识符被拆得过碎。
3. 含多模态 special 的对话样本要进语料，保证标记稳定出现。
4. 训完用 `check_tokenizer.py` 看：
   - `11` 是否 ≥2 tokens（individual 模式）
   - 中文 `chars_per_token`（越大越好，理想接近 1+）
   - special 无 missing
5. **冻结版本**：写入训练 manifest；改词表必须重训 embedding。

---

## 5. Special token 族（已预留）

见 `scripts/train_tokenizer.py` 中 `SPECIAL_TOKENS`：

- Role：`user` / `assistant` / `system` / `tool` / …
- 理解：`image_start/end`、`audio_*`、`video_*`
- 生成：`image_gen_*`、`audio_gen_*`、…
- Agent / memory：`tool_call`、`memory_read`、…

新增 special 只能 **追加到词表末尾** 并 `resize_token_embeddings`；不要插入中间改 id。

---

## 6. 与模型配置对齐

| 配置 | `vocab_size` |
|---|---|
| `ling_40m` / `63m` / `156m` / `1b` / `8b` | **65536**（统一） |

`train.py` 会用 `max(len(tokenizer), config.vocab_size)`；正式跑前应让二者一致，避免无意义的大 embedding。

---

## 7. 常见误区

| 误区 | 建议 |
|---|---|
| 给每个 emoji 加 special | 用 ByteLevel，靠语料频率 |
| 追求「数字也是单 token」 | 浪费词表；用 individual digits |
| 用 NFKC 强行归一 | 可能合并不该合并的字符；默认 NFC |
| 小语料训 48K | 词表学不满；smoke 用小 vocab，正式换大语料重训 |
| 训练中途改 special id | 旧 checkpoint 错位；必须冻结 |

---

## 8. 验收清单

- [ ] `tokenizer_report.json` 中 `digit_policy.individual_ok == true`
- [ ] `missing_specials == []`
- [ ] 中英 / 代码 / emoji probe `roundtrip` 可接受
- [ ] `check_tokenizer.py` 对 `11` 打印 `digit-friendly`
- [ ] 词表版本写入实验记录，与预训练 run 绑定
