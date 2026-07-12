# Change Log

## 2026-07-12

文档：tokenizer 定为多语言目标；`docs/tokenizer.md` 写入 FineWeb-2 语种配额、必下数据集、混合比例与执行顺序；同步 early-data-plan / README。

## 2026-07-11

词表统一 65K；配置按实测参数重命名：ling_40m/63m/156m/1b/8b；文档补充主流词表对照。

配置改为结构优先：取消硬凑整数参数量；1B 用 H=2048（弃 1792）；head_dim 统一 64/128。

## 2026-07-10

对齐各档参数量（meta 计数）：20M/50M/100M/1B/10B 名实相符；MM flow/latent 随档缩放；`flow_max_tokens`；`model_summary` 默认 meta 禁大模型实装。

训练监控：`--report-to`/`run-name`/W&B 接入 HF Trainer；默认 TensorBoard；自定义 loss/n_/ratio/batch 指标写入 dashboard。

开训硬门禁：缺 special / 非单 token 直接 FATAL；continuous 无像素探针 FATAL；marker≠path 报错；audio max_frames 对齐配置；支持 --resume-from-checkpoint。

多图 marker 全量对齐 + 截断同步裁剪像素；mixture 提高 gen 权重；train 监控 loss 量级；新增 docs/tokenizer.md；更新 README。

Tokenizer 加固：NFC + 逐位数字切分 + ByteLevel（emoji/符号无 UNK）；产出 report；新增 check_tokenizer；更新 README。

正确性加固：flow 仅 gen 槽；理解需 marker；audio length=0 跳过；loss 按 N×D 归一；标量 grid 展开。pytest 43、verify 14/14。

训练可训性收尾：混批按样本分流 codec/features；verify 对齐 continuous 数据流；train 启动 dataflow 探针。pytest 39、verify 14/14、train-ready OK。

训练可跑通加固：保留 image_gen_path；continuous 跳过 discrete codes；collator 可 pickle；audio pad 不污染 recon；新增 check_train_ready。pytest 39、train-ready OK。

全面检查：slot 预算默认 1 万；`image_patch_size` 可减 slot；修大网格 row/col emb；torchvision LPIPS 可用。pytest 39、verify 14/14。

去掉固定 image_size：按原图 H×W+patch 定 slot；max_image_side 仅防 OOM。支持非正方形；修复 Flow pad 槽泄漏。pytest 38、verify 14/14、可变分辨率 1-step train 通过。

图像改为原像素 crop/pad（`image_load_mode=crop`），`image_patch_size` 定 patch 边长；codec 不再整图降采样。重建接入 VGG-LPIPS（`codec_lpips_weight`）。pytest 38 通过。

Codec 加强为 conv patch-embed+残差网格，重建用 L1/多尺度/梯度；Flow 改为轻量空间 DiT（可选 CFG，默认 8 步）；修复 retrieval 当前 block 非因果泄漏。pytest 全过、verify 14/14。

图像/音频生成改为 Rectified Flow Matching：`loss_image_flow`/`loss_audio_flow`；推理 Euler ODE 采样连续 z 再 decode；`mm_gen_mode=flow` 为默认。pytest 37、verify 14/14。

改为连续 latent 主路径：Backbone 注入/生成均为连续 embedding（非离散 id）；image/audio loss 用 SmoothL1+像素/帧重建；VQ 仅作消融。pytest 36、verify 14/14。

端到端可训 codec 收尾：`pixel_values`/`audio_values`→codec→backbone，commit/recon 入总 loss；修复 collate 丢 `*_token_mask`；生产配置默认 online codec；`data-layout` 明确「分阶段课程、端到端参数」。pytest 36、verify 14/14。

有限数据训练加固：多 head loss 按 token 加权；train 自动对齐 block/window；接入 role_ids 与 image_grid；独立 pad；norm/bias 不衰减；SFT 失败不再误训 user。pytest 33、verify 13/13、2-step MM train 通过。

正确性加固：修复 memory/retrieval 未来泄漏（训练与逐步推理对齐）；`recurrent_depth` 默认/生产配置改为 1；generate 透传多模态 prefill；SFT label 改为 token-id 切分；modality_ids 仅标 slot。pytest 31、verify 13/13（含 stepwise/no-leak）。

优化数据对齐：Dataset 按特征/code 长度自动扩展 modality 标记占位；理解与生成标记分离（含 audio/video_gen）。重写 `docs/data-layout.md` 为唯一数据组织规范；样例不再依赖脆弱硬编码 span。pytest 27、verify 12/12 通过。

全面核验数据与计算通路：修复 manifest 双重拼接；模型接受 `image_features` 别名注入 vision projector。pytest 26、verify 12/12、真实 MM batch 三模态梯度与 train 1-step 均通过。

补充 VideoProjector(t,h,w)、高效多模态数据布局与 `LingMultimodalDataset`；`train.py` 支持 data-root/mixture 直接加载特征与 codes 联合训练。新增 `docs/data-layout.md` 与 `prepare_mm_sample.py`。
