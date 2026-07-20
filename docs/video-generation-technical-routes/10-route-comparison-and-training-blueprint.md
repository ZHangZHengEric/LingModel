# 10｜路线对比与可执行训练蓝图

## 1. 核心路线矩阵

| 维度 | 方案 | 优势 | 代价 | 代表 |
|---|---|---|---|---|
| 视频表示 | 3D continuous VAE | DiT 可并行、主流成熟 | 压缩损失 | Wan、Hunyuan、LTX、Sora |
| 视频表示 | discrete tokenizer | 可用 next-token 统一模态 | 串行与码本上限 | VideoPoet |
| 生成动力学 | Diffusion / Flow | 全时空联合去噪 | 多步推理 | 当前主流 |
| 注意力 | Full | 长程表达强 | `O(N²)` | HunyuanVideo 早期 |
| 注意力 | Window/Sparse | 长视频高效 | 跨窗口传播复杂 | W.A.L.T、Hunyuan 1.5 |
| 音视频 | 串联 V2A | 复用视频模型 | 双向同步弱 | Movie Gen V2A |
| 音视频 | 双流联合 | 时间同步与双向依赖 | 数据与训练更复杂 | LTX-2、SkyReels V4 |
| 多任务 | Mask/channel concat | 生成与编辑共主干 | 条件角色设计复杂 | SkyReels V4 |
| 高清 | Base + SR + interpolation | 大幅降成本 | 多模型误差链 | Imagen Video、SkyReels V4 |

## 2. 如果从零做研究模型

最稳妥的起点不是直接训练 10B 音视频大模型，而是：

```mermaid
flowchart TD
  A["阶段 0：数据与评估"] --> B["阶段 1：复用或训练 Video VAE"]
  B --> C["阶段 2：低分辨率短视频 T2V"]
  C --> D["阶段 3：图片 + 视频联合预训练"]
  D --> E["阶段 4：增加时长、分辨率和大运动"]
  E --> F["阶段 5：I2V / reference / edit 多任务"]
  F --> G["阶段 6：高质量 SFT 与偏好后训练"]
  G --> H["阶段 7：蒸馏、超分和部署"]
  H --> I["可选：音视频联合与长视频"]
```

## 3. 阶段 0：先建评估

固定一组可视化 prompt 与自动/人评维度：静态画质、提示词、动作、相机、身份、物理、编辑保持、音画同步。保存 seed、完整配置和所有中间 checkpoint。

VBench 提供 16 维自动评估；MovieGenBench 提供视频与声音 prompt；最终仍需成对人评，因为自动指标对审美和复杂错误的覆盖有限。

## 4. 阶段 1：Video VAE

先验证重建上限：

- 不动视频是否闪烁。
- 快速运动是否重影。
- 面部、手、文字和细线是否保留。
- 不同 FPS 与长片分块是否有边界。

VAE 没过关时训练 DiT 只会把压缩伪影学得更好。资源有限可直接复用公开 VAE。

## 5. 阶段 2–4：基础预训练

建议从 256–384p、短时长开始，模型可先做 1–2B：

1. 图片 + 短视频混合，学习外观与基础运动。
2. 使用 flow/velocity objective 与 3D RoPE。
3. 按 latent token 数分桶。
4. 逐步增加帧数、分辨率和大运动数据。
5. 监控静态偏置：motion score 不应随画质提升而下降。

若目标是本仓库的统一多模态模型，可先让视频 codec/flow head 独立稳定，再接语言/Agent 主干；不要同时从零训练 tokenizer、LLM、Video VAE、Audio VAE 和大 DiT。

## 6. 阶段 5：多任务条件

把 T2V、I2V、首尾帧、reference 和 edit 编成统一字段：

```text
task_type
text
target_video
known_video_or_frames
known_mask
reference_images/videos
camera_or_pose_controls
audio_reference
```

用 task-balanced sampler 控制比例。先让 I2V 学会“大运动而不丢身份”，再加入更难的局部编辑与多参考。

## 7. 阶段 6：SFT 与偏好

准备小而精的数据集，分别优化画质、动作、指令、身份和编辑保持。奖励必须多维；对每个 reward 做单独曲线和人工抽检，防止模型通过静态、慢镜、特写或过度电影色调投机。

## 8. 阶段 7：生产化

- CFG distill 与 step distill。
- 低清生成 + 空间超分 + 帧插值。
- FP8/INT8、offload、VAE tiling、attention cache。
- 失败检测与局部 retake。
- 水印、安全与素材授权。

## 9. 什么时候加入音频

如果目标只是动作研究，先做视频。若目标是对白、广告、音乐或完整短片，应在视频主干稳定后加入独立 Audio VAE 和非对称 audio stream，通过时间 cross-attention 联合训练。不要把后配音误当成联合音视频模型，也不要为了“统一”强迫音频使用 3D 视频位置编码。

## 10. 最短选型建议

- 想读清晰开放实现：HunyuanVideo 1.5。
- 想研究扩散 MoE：Wan 2.2。
- 想研究原生音视频：LTX-2。
- 想研究统一编辑与高分辨率级联：SkyReels V4。
- 想理解规模化时空 patch：Sora 技术报告。
- 想理解数据、偏好与低成本全流程：Seedance 1.0、Open-Sora 2.0。
- 想做当前产品选型：按 T2V/I2V/编辑/带音频分别盲测，不用单一总榜替代自己的素材集。

## 资料

- [VBench](https://github.com/Vchitect/VBench)
- [MovieGenBench](https://github.com/facebookresearch/moviegenbench)
- [Open-Sora 2.0](https://arxiv.org/abs/2503.09642)
- [HunyuanVideo 1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- [LTX-2 Trainer](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-trainer/README.md)
