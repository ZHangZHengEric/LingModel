# LingModel 数据组织（唯一规范）

本文是训练侧数据布局的**唯一权威说明**。实现见 `src/ling_model/dataset.py`，样例生成见 `scripts/prepare_mm_sample.py`。

目标：数据按本规范放好后，`scripts/train.py` 可直接联合训练（文本 + 图像 + 音频 + 视频）。

---

## 0. 分阶段课程 vs 端到端参数（必读）

| 概念 | 含义 |
|---|---|
| **分阶段** | 课程可以分：text-only → 多模态理解 → 联合生成；数据混合权重可逐步调整 |
| **端到端参数** | 多模态打开后，**encode/decode 参数必须在可训图里**，梯度回传到 codec |
| **连续 latent（默认）** | Backbone **不吃离散 id**；理解注入连续 embedding；生成用 **流匹配** 采样连续 z 再 decode |

```text
理解: pixels → codec.encode → 连续 z → latent_proj → 注入 token 流
生成: prompt → backbone 条件 → Flow Matching ODE 采样 z → codec.decode_latents → 像素
Loss:  文本 CE | 图像/音频 flow MSE(vθ, z1−z0) | codec recon
```

- **主路径**：`image_path` / `audio_path` / `image_gen_path`（`raw/`）→ 连续 codec + flow。
- **回退**：`features/*.pt`；`mm_gen_mode=regression` 可退回 SmoothL1；`mm_latent_mode=discrete` 为 VQ 消融。
- 配置：`mm_latent_mode=continuous`，`mm_gen_mode=flow`，`use_vq=false`，`flow_steps=8`（快优先；质量可开 `flow_cfg_scale>1`）。
- Codec：conv patch-embed + 残差网格块；重建用 L1 + 多尺度 + 梯度损失（感知代理）。
- 生成：轻量空间 DiT 速度场（patch 互相关注）+ Euler 采样。

---

## 1. 目录结构

本地开发时，建议把 `data_root` 放在与 `Sage/`、`ling/` **同级**的 `ling-data/` 下（不进代码仓）。见 [local-workspace.md](local-workspace.md)。

```bash
./scripts/init_local_data.sh   # 在 ling 仓库内执行，创建 ../ling-data/
```

```text
data_root/                      # 例如 ../ling-data/tier0
  manifests/
    train.jsonl                 # 轻量：文本 + 相对路径（可分片）
    train.shard-000.jsonl
  raw/                          # 端到端主路径（训练会读）
    image/{id}.png|.jpg|.pt     # RGB；.pt 为 [3,H,W] 或 dict
    audio/{id}.pt               # mel/SSL 帧 {"frames":[T,D]} 或 [T,D]
  features/                     # 离线特征（回退 / 视频暂用）
    image/{id}.pt               # float [N, D] 或 {"features", "grid_h", "grid_w"}
    audio/{id}.pt               # float [T, D]
    video/{id}.pt               # float [T, P, D] 或 flat [N, D] + frame_ids
  codes/                        # 生成目标（离散 code，供 modality head）
    image/{id}.pt               # long [N] 或 [N, Q]（默认取第 0 个 quantizer）
    audio/{id}.pt
    video/{id}.pt               # 可选
  mixture.json                  # 加权混合（可选）
```

路径一律相对 `data_root`。`train.py` 用 `--data-root` + `--mixture-config`（或 `--train-files`）加载。

---

## 2. 为什么这样组织

| 原则 | 做法 |
|---|---|
| 清单轻 | manifest 只存文本与路径，易分片、易审计 |
| 重数据随机访问 | 每样本一个文件，DataLoader worker 并行读 |
| 参数端到端 | 优先 `raw/` + 在线可训 codec；离线 `features/` 仅回退 |
| 课程可分阶段 | mixture 权重与 stage（pretrain/sft）可调，但 codec 不长期外挂冻结 |
| 联合预训练 | 同一 Trainer，用 mixture 权重采样不同 shard |

---

## 3. Manifest 字段

每行一个 JSON。文本三选一：`text` / `messages` / `prompt`+`completion`。

### 3.1 通用

| 字段 | 说明 |
|---|---|
| `id` | 样本 id（建议） |
| `text` / `messages` / `prompt`+`completion` | 文本流 |
| `modality` | `text` / `image` / `audio` / `video` / `mixed` |
| `train_roles` | SFT 时只训这些 role（默认 `assistant`） |

### 3.2 理解（优先在线 media）

| 字段 | 说明 |
|---|---|
| `image_path` / `audio_path` | **推荐**：`raw/` 相对路径 → `pixel_values` / `audio_values` |
| `image_feature` / `audio_feature` / `video_feature` | 回退：离线特征路径 |
| `image_span` / `audio_span` / `video_span` | 可选 `[start,end)`；**通常不写** |

文本里放标记即可，Dataset 会按 codec 槽位数或特征长度自动在标记之间插入占位：

```text
<|image_start|> ...自动扩展到 N 个槽... <|image_end|>
<|audio_start|> ... <|audio_end|>
<|video_start|> ... <|video_end|>
```

图像槽位数：`(H / image_patch_size) * (W / image_patch_size)`，**H/W 取自原图实际尺寸**（仅 pad 到 patch 对齐）。

- **`image_patch_size`**：每个 patch 的像素边长。**调大可显著减少 slot**（同图 512²：patch8→4096 slots，patch16→1024，patch32→256）。
- **`max_image_slots`**：硬预算，默认 **10000**；超出则中心裁剪（不降采样）。
- **`max_image_side`**：可选边长上限；默认 `0`（关闭），优先用 slot 预算。
- **`image_grid_bins`**：2D row/col 位置嵌入容量（默认 256）。
- Codec encode 只按 `patch_size` **向上 pad**。
- 重建损失：L1 + 多尺度 + Sobel + **LPIPS**（`codec_lpips_weight`，需 `torchvision`）。
- Batch 内不同分辨率：collate pad 到 batch 最大 H/W，并带 `pixel_hw`；模型按样本裁回真实尺寸再 encode。

**连续生成（默认 `mm_latent_mode=continuous` + `mm_gen_mode=flow`）必须用像素路径：**

| 任务 | 字段 |
|------|------|
| 理解图 | `image_path` + `<\|image_start\|>...<\|image_end\|>` |
| 生成图 | `image_gen_path` 或 `image_gen_paths` + `<\|image_gen_start\|>...<\|image_gen_end\|>`（可多对） |
| 理解图 | `image_path` 或 `image_paths` + `<\|image_start\|>...<\|image_end\|>`（可多对，与路径列表对齐） |
| 理解/生成音频 | `audio_path` / `audio_gen_path` + 对应 markers |

`image_codes` / `audio_codes` 仅在 `mm_latent_mode=discrete` 或 Dataset `skip_discrete_codes=False` 时使用。

### 3.3 生成（modality head 监督）

| 字段 | 说明 |
|---|---|
| `image_codes` / `audio_codes` / `video_codes` | 离散 code 文件路径 |
| `image_token_ids` / `audio_token_ids` | 也可直接内联 list |
| `*_gen_span` | 可选；**通常不写** |

对应标记（与理解标记分开，避免同句冲突）：

```text
<|image_gen_start|> ... <|image_gen_end|>
<|audio_gen_start|> ... <|audio_gen_end|>
<|video_gen_start|> ... <|video_gen_end|>
```

推理时：`generate_image()` = Flow Matching 采样连续 z → `image_codec.decode_latents`。

### 3.4 示例行

```json
{"id":"i1","modality":"image","text":"<|user|>描述图片<|end_turn|><|assistant|><|image_start|><|image_end|>一只猫<|end_turn|>","image_path":"raw/image/001.png"}
```

```json
{"id":"g1","modality":"image","text":"<|user|>画一只猫<|end_turn|><|assistant|><|image_gen_start|><|image_gen_end|><|end_turn|>","image_gen_path":"raw/image/001.png"}
```

回退（仅调试 / 兼容）：

```json
{"id":"i_old","modality":"image","text":"...<|image_start|><|image_end|>...","image_feature":"features/image/001.pt"}
```

Agent / 工具 / 坐标：全部写在文本流里，走统一 `lm_head`，不另开 head。

---

## 4. 特征 / Code / Raw 文件格式

| 类型 | 接受格式 |
|---|---|
| 原始图像 | PNG/JPEG；或 `.pt` `[3,H,W]` / dict(`pixels`)，归一化到 `[-1,1]` |
| 原始音频帧 | `.pt` `[T,D]` 或 `{"frames":[T,D]}`（`D=audio_frame_dim`） |
| 图像特征（回退） | `Tensor[N,D]` 或 `{"features":[N,D], "grid_h"?, "grid_w"?}` |
| 音频特征（回退） | `Tensor[T,D]` |
| 视频特征 | `Tensor[T,P,D]` 或 flat + `frame_ids`；dict 同理 |
| 图像/音频 code | `LongTensor[N]` 或 `[N,Q]`（多 quantizer 时默认用第 0 列） |

在线路径下，`D` 由 codec `latent_dim` 决定，再经 `image_latent_proj` / `audio_latent_proj` 映射到 `hidden_size`。  
回退路径下，特征 `D` 需与 `vision_hidden_size` / `audio_hidden_size` / `video_hidden_size` 一致。

建议：`image_vocab_size == image_codebook_size`，`audio_vocab_size == audio_codebook_size`。

---

## 5. 训练时数据如何进模型

```text
manifest 行
  → tokenize 文本
  → 按标记自动扩展占位（对齐 codec 槽 / 特征长度）
  → 优先加载 raw → pixel_values / gen_pixel_values / audio_values
  → 否则懒加载 features/*.pt
  → collate pad
  → LingForCausalLM
       pixel_values       → image_codec → latent_proj → 注入（+ codec_loss）
       audio_values       → audio_codec → latent_proj → 注入（+ codec_loss）
       image_gen_token_mask + gen_pixel_values → flow MSE（仅生成槽；理解槽不做 flow）
       audio_gen_token_mask + gen_audio_values → flow MSE
       image_features     → vision_projector（回退）
       labels             → lm_head CE
       total += codec_loss_weight * codec_loss
```

**正确性约定（训练质量）：**
- `loss_image_flow` / `loss_audio_flow` **只**在 `*_gen_token_mask` + `gen_*` 媒体上计算；纯理解 batch 只有 `loss_codec` + text CE。
- 理解路径必须带 `<|image_start|>` / `<|audio_start|>`；仅有 `image_path` 而无理解标记时不会注入。
- Flow / latent 回归的 token 平衡按 **元素数 N×D** 归一，避免 `latent_dim` 放大压制 text CE。
- 音频 `audio_lengths=0` 的 collate 占位不参与 encode / recon。
位置编码：

| 模态 | 模态内 | Stream 内 |
|---|---|---|
| 图像 | `row_emb + col_emb` | modality + block-local RoPE + segment |
| 音频 | `time_emb` | 同上 |
| 视频 | `time + row + col` | 同上 |

---

## 6. Mixture（联合预训练）

`mixture.json`：

```json
{
  "mixture": [
    {"path": "manifests/text.jsonl", "weight": 0.55},
    {"path": "manifests/image.jsonl", "weight": 0.20},
    {"path": "manifests/audio.jsonl", "weight": 0.15},
    {"path": "manifests/video.jsonl", "weight": 0.10}
  ]
}
```

建议：from-scratch 早期文本略高，再逐步拉平。同一模型联合训即可（分阶段是数据/权重，不是冻结 codec）。

---

## 7. 一键样例与训练

```bash
# 生成规范样例树（含 raw/ + 回退 features/）
PYTHONPATH=src python scripts/prepare_mm_sample.py --output examples/mm_data --hidden 384

# tokenizer（需含多模态 special tokens）
python scripts/train_tokenizer.py \
  --input examples/mm_data/manifests/train.jsonl \
  --output-dir outputs/tokenizer-mm --vocab-size 512

# 联合预训练（默认 prefer_online_media=True）
PYTHONPATH=src python scripts/train.py \
  --stage pretrain \
  --model-config configs/model/ling_40m.json \
  --tokenizer outputs/tokenizer-mm \
  --data-root examples/mm_data \
  --mixture-config examples/mm_data/mixture.json \
  --train-config configs/train/pretrain.json \
  --output-dir outputs/ling-20m-mm \
  --block-size 256 --max-steps 5 --no-pack-documents \
  --dataloader-num-workers 0 \
  --report-to tensorboard --run-name mm-smoke
```

监控：默认 `report_to=["tensorboard"]`，事件写在 `output-dir/tb`；W&B 用 `--report-to wandb`。自定义指标见 README「训练监控」。

纯文本：

```bash
PYTHONPATH=src python scripts/train.py \
  --stage pretrain --text-only \
  --model-config configs/model/ling_40m.json \
  --tokenizer outputs/tokenizer-mm \
  --data-root examples \
  --train-files sample_train.jsonl \
  --train-config configs/train/pretrain.json \
  --output-dir outputs/ling-20m-text \
  --max-steps 5 --no-pack-documents
```

核验：

```bash
PYTHONPATH=src python scripts/verify_model.py
PYTHONPATH=src python -m pytest
```

---

## 8. 实践约定

1. **优先 `image_path`/`audio_path`，少用离线特征**：特征只作回退。  
2. **优先写标记，少写 span**：span 易因 tokenizer 变化错位；自动扩展更稳。  
3. **理解与生成用不同标记**：`image_*` vs `image_gen_*`，音频/视频同理。  
4. **分片**：大库按 `train.shard-*.jsonl` 切，在 mixture 里分别加权。  
5. **许可与来源**：大规模数据的选型见 `docs/early-data-plan.md`；**落盘格式以本文为准**。

## 9. 正确性约束（训练/推理必须满足）

| 约束 | 说明 |
|---|---|
| 因果性 | local attention、retrieval、recurrent memory 都不可读未来 token |
| 训练=逐步推理 | full forward 与 token-by-token decode logits 应对齐（`verify_model.py`） |
| mask ≤ slots/features | 注入时 `sum(token_mask) <= feat_len`；collate 可 pad，不可少 |
| modality_ids | 默认 text；仅理解/生成 slot 标对应模态 |
| role_ids | 由 `<|user|>/<|assistant|>/...` 解析，供 `role_emb` |
| `recurrent_depth` | 生产配置为 1；`>1` 且带 KV 时 decode 会强制降为 1 |
| generate 多模态 | prefill 经 `prepare_inputs_for_generation` 透传 `image/audio/video_*` |
| 多 head loss | token 加权：`sum(w·CE_sum)/sum(w·n)`，避免稀疏 code 冲垮文本 |
| codec loss | `codec_loss_weight * recon`（连续）或含 VQ commit（消融） |
| flow loss | `loss_image_flow` / `loss_audio_flow`：MSE(vθ(z_t,t,cond), z1−z0) |
| 在线 codec 梯度 | `pixel_values` 路径下 codec 有 grad；flow 路径下 `image_flow` 有 grad |
| 尺度对齐 | `train.py` 在 `block_size < model.block_size` 时自动缩小模型 block/window |

### 有限数据训练建议

1. 先 `--text-only` 跑通文本，再开 mixture（课程分阶段）。  
2. 开多模态后保持 `use_online_*_codec=true` + `mm_gen_mode=flow`，用 `raw/` 喂像素/帧。  
3. 小数据 smoke：`--block-size 128~512`（脚本会同步缩小 `model.block_size`）。  
4. 看日志里的 `loss_text` / `loss_image_flow` / `loss_codec` / `n_*`。  
5. 用独立 `<|pad|>`，不要把 EOS 当 pad。  
6. SFT 必须含 `<|assistant|>/<|end_turn|>`；解析失败时该样本文本 CE 为 0（不再误训 user）。

核验命令：

```bash
PYTHONPATH=src python -m pytest
PYTHONPATH=src python scripts/verify_model.py
```
