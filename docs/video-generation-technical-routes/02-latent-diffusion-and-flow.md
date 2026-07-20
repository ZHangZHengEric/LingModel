# 02｜视频潜空间扩散与 Flow Matching

## 1. 整段加噪，而不是逐帧画图

给 clean video latent `z₀` 采样噪声 `ε` 和时间 `t`：

```text
zₜ = α(t) z₀ + σ(t) ε
```

DiT 同时看到整段带噪 latent，因此一次预测可以关联前后帧。它学的不是“下一帧是什么”，而是“当前整个时空体应该向更干净的视频怎样移动”。

## 2. 扩散目标

常见参数化包括：

- `ε-prediction`：预测加入的噪声。
- `x₀-prediction`：预测干净 latent。
- `v-prediction`：预测结合数据与噪声的速度变量。

它们可以通过已知的 `α,σ` 相互转换，但训练稳定性、不同噪声区间的权重和 solver 适配不同。

## 3. Flow Matching / Rectified Flow

Flow Matching 直接学习连续速度场 `vθ(z,t,c)`，把简单噪声分布沿 ODE 运到视频数据分布：

```text
dz/dt = vθ(z,t,c)
```

若采用简单直线路径，训练目标近似为从噪声指向数据的位移。Rectified Flow 倾向把路径拉直，让较少求解步也能到达合理样本。现代视频 DiT 常使用 flow/velocity 表述，但具体噪声路径、时间采样和 loss weighting 是重要实现差异。

## 4. 视频特有的困难

### 同时满足空间和时间

模型可能生成单帧很漂亮、运动却错误。视频 loss 若被大量静态背景像素主导，模型会偏向“小运动更安全”。数据采样、运动重加权和后训练奖励因此很重要。

### 高噪声与低噪声任务不同

Wan 2.2 用 high-noise expert 决定构图和大运动，用 low-noise expert 恢复纹理。即使不用 MoE，很多系统也会按噪声区间调整 loss、采样器或训练数据。

### 条件泄漏与 I2V 不动

I2V 把首帧条件给得过强时，模型最容易的解是复制首帧，产生“会呼吸的照片”。训练必须包含足够的大运动样本，并避免条件直接覆盖全部未来 latent。

## 5. 级联扩散

Imagen Video 的经典方案是：低分辨率 base video → 时间超分 → 空间超分。现代系统仍保留同一思想，只是 base 常在 latent 中生成，SR/插帧可能是独立 DiT、CNN 或 diffusion。

SkyReels V4 的做法更明确：低分辨率完整序列保证全局动态，高分辨率关键帧锁定细节，再做超分和插帧。

## 6. 推理步与质量

完整模型可能需要 30–50 步，蒸馏版可降到 4–8 步。步数减少首先损害的通常是：

- 复杂动作和多主体交互。
- 微小面部与手部细节。
- 提示词中的少见关系。
- 音画同步和编辑边界。

评估速度时要同时记录模型版本、分辨率、时长、采样步、CFG、是否超分和硬件。

## 7. 与自回归路线对比

Diffusion/Flow 可并行更新整个时空网格，适合连续视觉 latent；自回归模型按 token 顺序生成，训练目标简单、可统一模态，但长视频 token 串行成本和误差累积很大。当前头部生产系统仍以连续 latent DiT 为主，自回归更多作为研究路线或高层规划器。

## 资料

- [Video Diffusion Models](https://arxiv.org/abs/2204.03458)
- [Imagen Video](https://imagen.research.google/video/paper.pdf)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Wan 2.2](https://github.com/Wan-Video/Wan2.2)
- [SkyReels V4](https://arxiv.org/abs/2602.21818)
