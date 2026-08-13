# Change Log

## 2026-08-12

实现 V1 独立工程基线：新增严格配置、统一 schema v1 JSONL、非对称 f8c16 VAE（Encoder 43.0M / Decoder 106.7M）、semantic/source-latent 双图片表示、成熟 LLM + LoRA、带二维位置和 row token 的统一序列、一步 stochastic direct generator、图片理解文字生成、三阶段训练、torchrun DDP、原子 checkpoint、自包含部署、推理/评测/数据验证 CLI，以及覆盖训练与推理闭环的自动测试。MeanFlow/Shortcut 仍保留为后续质量实验候选，不伪装成已完成能力。

仓库改为顶层版本隔离：`v1/` 仅保留独立图片生成产品线的讨论文档和空实现区；现有源码、配置、脚本、测试与工程文档整体迁入 `v2/`；跨版本图片/视频调研迁入 `research/`。根目录不再提供默认训练入口。

V1 明确使用成熟语言/语音组件，不训练统一 image/audio/video VAE，也不从零训练全模态 Agent backbone；但 V1 的 Stage 2 会联合适配成熟 LLM 与视觉模块。V2 才承载自研 Agent Core、连续状态桥与原生视频 Agent 研究。

V1 模型设计收敛为可变尺寸 continuous image patches、共享输入/输出图片协议、LLM 一维位置加图片二维位置，以及不区分生成/编辑模式的统一视觉补全。部署合约固定为 1-NFE 图片生成网络加一次 codec decode；MeanFlow、Shortcut、对抗生成或蒸馏的具体一步 objective 留给同预算实验决定。

新增 V1 学术型总体结构图，明确成熟 LLM 是文本与连续视觉 token 共同经过的中央主干，其后仅为视觉 hidden states 增加 One-step Visual Generator 与 VAE Decoder。

V1 训练路线由原五阶段简化为三个实际训练阶段：Continuous VAE、基础一步文生图、同一 checkpoint 继续训练统一生成/编辑/补全。原“视觉 token 对齐”和“One-step Generator”不再拆开训练；扩分辨率与部署不再计作模型训练阶段。新的训练图逐阶段标出所需数据、训练模块、冻结模块和 checkpoint 产物。

根据 LLaVA、VILA、MetaMorph、Janus、Transfusion 等公开训练路线修正 V1：永久冻结 LLM 无法保证形成适合图片生成的目标视觉 hidden states。Stage 2 改为联合训练 LLM LoRA/选定层、Visual Latent Head 与 One-step Generator，并混合纯文本、视觉理解和视觉生成数据；Stage 3 明确为多模态 instruction tuning。输入图片理解新增独立 Semantic Image Encoder + Understanding Projector，与精细 VAE generation path 解耦。同步重画总体结构图和训练图。

统一编辑与生成定义：删除 known-target-patch copy 和编辑/补全专用路径。可选输入图片产生 semantic tokens 与 source VAE latent tokens，作为同一个 LLM/Generator 的上下文；文生图、编辑、补全都通过同一个 One-step Visual Generator 预测完整 target VAE latent grid，并解码成完整新图片。未修改区域由 source→target 训练和 preservation loss 学会保持，而不是 runtime 硬复制。

进一步收紧输入 contract：模型语义输入只有文字和可选图片。编辑/补全不再接收 mask、target geometry、knownness 等额外输入，输出尺寸继承输入图片；文生图由 LLM 先生成图片宽高 header，runtime 仅在内部追加完整 visual query grid。随机状态移入 One-step Generator 内部，所有语义条件都先经过 LLM。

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
