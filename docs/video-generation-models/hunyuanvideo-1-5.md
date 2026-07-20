# HunyuanVideo 1.5：8.3B DiT、3D causal VAE 与稀疏时空注意力

更新日期：2026-07-20

## 一句话判断

HunyuanVideo 1.5 是学习“可训练、可部署视频 DiT”最实用的开放模型之一：8.3B DiT 配 3D causal VAE，空间压缩 16×、时间压缩 4×；SSTA 稀疏注意力降低长序列成本，另用少步超分模型输出 1080p。

## 核心结构

```mermaid
flowchart LR
  T["中文/英文提示词"] --> E["语言 + glyph-aware 文本编码"]
  V["视频或图片"] --> C["3D causal VAE"]
  C --> L["压缩 latent"]
  E --> D["8.3B Diffusion Transformer"]
  L --> D
  D --> N["去噪 latent"]
  N --> C2["VAE Decoder"]
  C2 --> B["基础分辨率视频"]
  B --> SR["少步 Video Super-Resolution"]
  SR --> O["1080p 视频"]
```

### 3D causal VAE

输入 `[B,3,T,H,W]` 被压成时空 latent。16× 空间、4× 时间压缩显著减少 token；causal 时间卷积让某一 latent 只依赖当前和过去帧，更适合扩展与流式处理。训练数据帧数需满足 `T=4n+1`，对应因果编码边界。

### 8.3B DiT

DiT 在 latent patch 上联合建模空间、时间和文本条件，统一支持 T2V/I2V、多时长和多分辨率。

### SSTA

Selective and Sliding Tile Attention 把时空 token 分块，只保留更有价值或局部滑动范围内的 KV block，避免全注意力对所有时空 token 做二次复杂度计算。官方报告在 10 秒 720p 上相对 FlashAttention-3 获得 1.87× 端到端加速。

## 生成过程

1. 文本编码器产生语义和字形相关条件。
2. T2V 从随机视频 latent 开始；I2V 把首帧 VAE latent 作为已知条件。
3. DiT 在噪声时间上迭代预测速度/去噪方向。
4. VAE 解码成 480p 或 720p 视频。
5. 少步 VSR 网络提升到 1080p，并修复细节与部分畸变。

## 如何训练

官方训练代码与报告给出了清晰路线：

1. **数据整理**：图片与视频混合，按分辨率、时长和质量分桶；样本提供 `pixel_values`、`text` 与 `data_type`。
2. **渐进预训练**：从较低分辨率/较短时长开始，逐步增加时空 token，降低早期训练成本并稳定运动学习。
3. **T2V/I2V 混合**：训练脚本通过 `i2v_prob` 把一部分视频样本转换为首帧条件任务。
4. **后训练**：继续优化运动一致性、审美、提示词服从和人类偏好。
5. **优化器与并行**：官方使用 Muon；支持 FSDP、sequence/context parallel、gradient checkpointing。
6. **蒸馏与超分**：CFG distill、step distill 与独立 SR checkpoint 缩短推理路径。
7. **微调**：支持 full fine-tuning 和 LoRA；低显存可 offload，官方最低推理配置约 14 GB VRAM。

## 为什么值得学习

它同时公开了模型、训练器、数据字段、分布式策略和多种蒸馏权重，能把“视频生成论文”落到实际工程。代价是完整 8.3B 训练仍需要多卡，公开脚本适合继续训练和 LoRA，不代表能用少量数据从零复现基础模型。

## 主要资料

- [HunyuanVideo 1.5 官方仓库](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- [HunyuanVideo 1.5 技术报告](https://arxiv.org/abs/2511.18870)
- [HunyuanVideo 早期系统仓库](https://github.com/Tencent-Hunyuan/HunyuanVideo)
