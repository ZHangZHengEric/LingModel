# LingModel V1

V1 是独立的 LLM-centric 一步图片生成实现。外部语义输入只有文字与可选输入图片；输入图在内部产生 semantic tokens 与 source VAE latent tokens，两者都进入同一个 LLM。文生图、编辑、补全和多参考生成使用同一个 One-step Visual Generator，始终输出完整的新图片。

当前代码已经实现：

- 非对称 continuous VAE：默认 `f8c16` 生产配置实测 Encoder 43.0M、Decoder 106.7M、总计 149.8M 参数，Decoder/Encoder 为 2.48×；bottleneck 使用线性复杂度 spatial mixer。
- VAE 像素、KL、VGG perceptual 训练；PatchGAN 仅保留为后期消融，首个基线不启用。
- Hugging Face 成熟 LLM、SigLIP 系 semantic encoder，以及离线 tiny/conv 测试后端。
- 同一 LLM 序列中的 text、semantic image、source latent、二维位置、row token 和完整 target visual query grid；生产配置将 source latent 做 2× merge 以把细节条件 token 降低 4 倍，target grid 不降采样。
- 线性网格复杂度的一步 stochastic visual generator；当前已实现并验证的 objective 是 direct stochastic regression baseline，MeanFlow/Shortcut 尚未冒充为已实现能力。
- Stage 1 VAE、Stage 2 multimodal base、Stage 3 SFT，共用同一 JSONL 数据标准和训练入口。
- `PreTrainedConfig`/`PreTrainedModel`、标准 `config.json + model.safetensors`、
  `transformers.Trainer`、Accelerate、DeepSpeed ZeRO-2/3、混合精度与梯度累积。
- 文生图、编辑推理与 PSNR/SSIM/延迟评测入口。

模型设计仍见 [模型设计](docs/model-design.md)，训练含义见 [训练路线](docs/training-blueprint.md)，可执行数据格式见 [统一数据标准](docs/data-standard.md)。

## 安装

```bash
cd v1
python -m venv .venv
.venv/bin/pip install -e ".[dev,train]"
# perceptual VAE training 还需要：
.venv/bin/pip install -e ".[perceptual]"
# LPIPS/rFID 评估与 DeepSpeed 分别安装：
.venv/bin/pip install -e ".[metrics,deepspeed]"
```

## 数据验证

三个阶段都读取相同的 schema v1 JSONL：

```bash
ling-v1-validate-data --manifest data/train.jsonl --data-root data
```

Stage 1 最小索引行就是：

```json
{"id":"image-000001","task":"reconstruction","target_image":"任意子目录/a.webp"}
```

图片文件夹只是存储位置，训练器不扫描或假设它的目录结构；相对路径基于 `--data-root`，
也允许绝对路径。宽高、哈希和 metadata 都是可选索引信息。

`target_image`/`target_text` 是训练监督，不是推理输入；单条记录二选一。manifest 不接受 mask、target geometry、knownness、target latent 或随机噪声字段。

Stage 1 不需要 caption。已有图片目录时，可以直接生成经过基础过滤、文件级去重和
确定性 train/validation/test 划分的 manifest：

```bash
ling-v1-prepare-vae-data \
  --image-dir /datasets/natural-images \
  --image-dir /datasets/text-rich-images \
  --data-root /datasets \
  --output data/vae.jsonl \
  --validation-ratio 0.01 \
  --test-ratio 0.001

ling-v1-validate-data --manifest data/vae.jsonl --data-root /datasets
```

默认只过滤损坏和文件内容完全重复的图片，不再按短边、总像素或宽高比丢弃样本。
索引可以引用任意层级、任意命名和多种图片格式；训练只读取 JSONL 中的路径，不依赖
图片目录布局。需要质量过滤时再显式传 `--min-side`、`--min-pixels` 或
`--max-aspect-ratio`。正式训练前仍应进行感知去重、清晰度/水印/NSFW/许可证过滤。

## 三阶段训练

Stage 1：

```bash
ling-v1-train \
  --config configs/model/vae_f8c16_asymmetric.json \
  --train-config configs/train/vae.json \
  --manifest data/train.jsonl --data-root data
```

所有原始大小都可进入数据集；生产 VAE 配置不设固定长边上限，loader 保持宽高比并分配动态 bucket，再用
`data.max_image_pixels` 控制单样本显存预算。首轮预算是 `512×512` 等价像素，每卡
batch=1、累积 16 次；这表示“不因原始尺寸过滤”，不表示把 8K 原图原尺寸塞进显存。
VAE 本身可处理任意高宽并自动补齐到 f8 倍数。默认 L1 + KL + VGG perceptual，
不启用 GAN；配置关闭水平翻转，避免制造镜像文字监督。

训练中断后完整恢复：

```bash
ling-v1-train \
  --config configs/model/vae_f8c16_asymmetric.json \
  --train-config configs/train/vae.json \
  --manifest data/vae.jsonl --data-root /datasets \
  --resume-from outputs/vae/checkpoint-00010000
```

在独立 validation split 上评估确定性 posterior mean 重建：

```bash
ling-v1-evaluate \
  --stage vae \
  --model outputs/vae/final-model \
  --config outputs/vae/config.json \
  --manifest data/vae.jsonl --data-root /datasets \
  --split validation --max-batches 10000 \
  --metrics psnr,ssim,lpips,rfid
```

Stage 2 必须显式加载已验收的 Stage 1 VAE，生产配置默认对成熟 LLM 注入 LoRA：

```bash
ling-v1-train \
  --config configs/model/vae_f8c16_asymmetric.json \
  --train-config configs/train/base.json \
  --vae-pretrained outputs/vae/final-model \
  --manifest data/train.jsonl --data-root data
```

Stage 3 从 Base 完整模型初始化，并继续使用同一个 VAE：

```bash
ling-v1-train \
  --config configs/model/vae_f8c16_asymmetric.json \
  --train-config configs/train/sft.json \
  --vae-pretrained outputs/vae/final-model \
  --init-from outputs/multimodal_base/final-model \
  --manifest data/train.jsonl --data-root data
```

恢复中断训练使用 `--resume-from outputs/.../checkpoint-XXXXXXXX`；它会恢复模型、optimizer、scheduler、AMP scaler、判别器以及 Python/NumPy/PyTorch RNG。

## Transformers / DeepSpeed 训练

默认训练后端就是 `transformers.Trainer`。单机多卡可直接用 torchrun；DeepSpeed ZeRO-2：

```bash
torchrun --nproc-per-node=8 -m ling_v1.cli.train \
  --config configs/model/vae_f8c16_asymmetric.json \
  --train-config configs/train/base.json \
  --vae-pretrained outputs/vae/final-model \
  --manifest data/train.jsonl --data-root data \
  --deepspeed configs/distributed/deepspeed_zero2.json
```

ZeRO-3 将最后一项替换为 `deepspeed_zero3.json`。本机没有 GPU/DeepSpeed runtime，
因此已验证 Trainer 参数透传、配置结构和单进程 checkpoint；正式集群仍需做一次多卡
smoke 后再声明吞吐与稳定性。若专门做双 optimizer GAN 消融，显式设置
`train.trainer_backend=native`，该路径不支持 DeepSpeed。

## 推理

文生图只传文字；编辑/补全额外传输入图片，模型仍完整生成新图：

```bash
ling-v1-generate \
  --model outputs/instruction_tuning/final-model \
  --prompt "把天空变暗，保持其他内容" \
  --input-image source.png --seed 42 --output result.png
```

不传宽高时，编辑继承输入图；纯文生图由 LLM size head 产生内部 header。`--seed` 只是 Generator 内部随机状态的复现控制，不是 LLM 语义输入。

图片理解/问答也经过同一 LLM：

```bash
ling-v1-understand \
  --model outputs/instruction_tuning/final-model \
  --prompt "这张图里有什么？" --input-image source.png
```

## 验证

```bash
pytest -q
ruff check src scripts tests
python scripts/smoke_test.py
```

最小 smoke 配置仅验证计算图、数据流、checkpoint 和 CLI，不代表图片质量。生产训练必须先用独立验证集验收 VAE，再扩大 Base/SFT 训练。
