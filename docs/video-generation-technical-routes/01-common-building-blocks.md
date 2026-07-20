# 01｜视频生成系统的共同积木

## 1. 输入条件

视频模型可能同时读取：

- 文本：主体、动作、场景、镜头、时间线、对白和音效。
- 首帧/尾帧：固定视频两端的视觉状态。
- 参考图：人物、商品、服装、场景或风格。
- 参考视频：动作、运镜、节奏、姿态或需要编辑的原片。
- 音频：对白、音乐、节拍、环境声或驱动表演。
- 结构控制：depth、pose、segmentation、optical flow、camera path、mask。

条件编码器不只要提取“是什么”，还要知道素材扮演什么角色。同一张图作为 `<FIRST_FRAME>` 与 `<REFERENCE_PERSON>` 会产生完全不同的约束。

## 2. Video VAE

直接生成 RGB 视频的成本极高。Video VAE 把：

```text
[B, 3, T, H, W] → [B, C, T/f_t, H/f_s, W/f_s]
```

压缩率有三个轴：时间 `f_t`、高度和宽度 `f_s`。例如 HunyuanVideo 1.5 使用时间 4×、空间 16×；LTX-2 视频 VAE 约时间 8×、空间 32×。

### 为什么必须保留时间

逐帧 2D VAE 能重建每张图，却可能让相邻帧的纹理、颜色和身份抖动。3D convolution 或时空 attention 会联合编码多个帧，把运动和一致性写入 latent。

### Causal 与 non-causal

- causal encoder 的第 `t` 个 latent 只依赖当前和过去帧，适合延长、流式和任意长度切块。
- non-causal encoder 可查看前后文，离线重建质量可能更高，但边界与在线使用更复杂。

VAE 不是无损压缩。压得越狠，DiT token 越少，但快速运动、细线、文字和面部细节越可能在生成前就丢失。

## 3. Patchify 与时空位置

VAE latent 还会切成 patch。token 数近似为：

```text
N = (T/f_t/p_t) × (H/f_s/p_h) × (W/f_s/p_w)
```

模型需要知道 token 在 `(t,y,x)` 的位置，常用 3D RoPE 或分轴位置编码。图片是 `T=1` 的特例，因此同一主干能混合图片和视频训练。

## 4. 文本与多模态编码器

早期系统常用 T5/CLIP；大型系统逐渐使用 LLM/MLLM，因为复杂视频 prompt 包含动作顺序、镜头语言、物理关系和对白。HunyuanVideo 使用大语言模型条件，LTX-2 从 Gemma 多层提取特征，SkyReels V4 用 MMLM 解释多模态指令。

生成主干通常通过 cross-attention 读取条件，也可能把文本、视频和参考 token 拼进同一序列做 full attention。

## 5. Video DiT / MMDiT

DiT 是在噪声 latent patch 上运行的 Transformer。一个 block 通常包含：

1. 时空 self-attention。
2. 文本/参考 cross-attention，或文本与视频联合 attention。
3. 由扩散时间调制的 AdaLN。
4. FFN。

MMDiT 让文本、视频、音频或参考模态有各自投影和参数，再通过联合/交叉注意力交换信息。它避免不同模态被迫共用完全相同的表示宽度。

## 6. 采样器、CFG 与解码器

训练只教会一个向量场或去噪方向；推理还需 ODE/SDE solver 在若干时间步上积分。CFG 把有条件和无条件预测的差放大，提高指令服从，但过强会让运动僵硬、颜色过饱和或细节破碎。

最后由 VAE decoder 把 latent 还原为视频。生产系统常再做空间超分、帧插值、去闪烁、颜色和声音后处理。

## 7. 训练与推理的最短伪代码

```text
训练：
  z0 = video_vae.encode(video)
  t, noise = sample()
  zt = noise_schedule(z0, noise, t)
  cond = condition_encoder(inputs)
  pred = video_dit(zt, t, cond)
  loss = target_loss(pred, z0, noise, t)

推理：
  z = gaussian_noise(target_shape)
  for t in solver_schedule:
      z = solver_step(z, video_dit(z, t, cond))
  video = video_vae.decode(z)
```

## 资料

- [Sora 技术报告](https://openai.com/index/video-generation-models-as-world-simulators/)
- [HunyuanVideo 1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- [LTX-Core](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/README.md)
- [W.A.L.T](https://research.google/pubs/photorealistic-video-generation-with-diffusion-models/)
