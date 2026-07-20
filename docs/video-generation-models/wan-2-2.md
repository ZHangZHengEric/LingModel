# Wan 2.2：按噪声阶段分工的双专家视频扩散模型

更新日期：2026-07-20

## 一句话判断

Wan 2.2 把 Mixture-of-Experts 引入视频扩散：高噪声专家负责早期布局和大运动，低噪声专家负责后期纹理和细节。A14B 系列总计约 27B 参数，但每个去噪步只激活约 14B；另有 5B 高压缩模型统一支持 T2V/I2V。

## 与当前榜单的关系

Arena 当前头部线上版本是闭源的 Wan 2.7：T2V Lab Rank 7、I2V Lab Rank 5。Wan 2.7 的结构没有像 2.2 一样开放，因此本篇分析 2.2：它是理解 Wan 家族架构最可靠的一手实现，不把 2.2 细节直接声明成 2.7 细节。

## 核心结构

### 噪声阶段 MoE

扩散生成的早期与晚期任务不同：

- 高噪声阶段几乎看不到具体纹理，需要决定构图、主体位置、镜头和大尺度运动。
- 低噪声阶段全局结构已经形成，需要恢复边缘、材质、面部和局部运动。

Wan 2.2 因此使用两个完整专家：

```text
噪声大 / SNR 低  → High-noise Expert → 全局布局和运动
达到 SNR 阈值     → 切换专家
噪声小 / SNR 高  → Low-noise Expert  → 纹理与细节
```

这不是 token-level router；路由依据是整个扩散步的 SNR，因此同一步的所有 token 进入同一个专家。优点是实现稳定、显存接近单个 14B；代价是存储总权重变大，两个专家之间的知识衔接需要训练好。

### 高压缩 TI2V-5B

Wan2.2-VAE 对 `(T,H,W)` 做 `4×16×16` 压缩，patchify 后有效压缩达到 `4×32×32`。5B dense DiT 在这个 latent 上统一学习 T2V 与 I2V，可生成 720p、24 FPS 视频并在消费级 GPU 上运行。

## 生成过程

1. 文本由语言编码器变成条件；I2V 还编码首帧。
2. 视频 VAE 定义紧凑的时空 latent 网格。
3. 从 Gaussian noise 开始迭代。
4. 前半程由 high-noise expert 建立场景和运动。
5. 达到 SNR 阈值后切到 low-noise expert 修复细节。
6. VAE 解码回帧序列；音频不属于基础 Wan 2.2 T2V/I2V 的联合输出。

## 如何训练

官方说明升级来自三部分：MoE、更多更高质量数据、高压缩视频生成。可复现训练的关键逻辑是：

1. 先准备或训练能够稳定重建动作的时空 VAE。
2. 在图片和视频 latent 上预训练单一扩散/流主干，学习文字条件与基础时空分布。
3. 从基础权重初始化两个专家，根据噪声/SNR 区间给专家分配训练样本。
4. 混合 T2V 与 I2V；I2V 对首帧 latent 做强条件，训练模型生成剩余时序。
5. 用高质量和审美数据继续训练，并部署 Ulysses sequence parallel、FSDP 与 FlashAttention。

Wan 2.2 仓库主要提供推理；官方没有像 HunyuanVideo 1.5 那样给出同等完整的基础预训练脚本与数据配方。

## 研究价值与局限

它证明扩散不同噪声阶段可以像不同任务一样分配专家，避免所有参数每一步都参与。它适合研究容量扩展与高压缩 VAE，但 27B 权重下载和双专家维护仍重，5B 版本则更适合本地实验。

## 主要资料

- [Wan 2.2 官方仓库](https://github.com/Wan-Video/Wan2.2)
- [Wan 2.1 技术报告](https://arxiv.org/abs/2503.20314)
- [Arena Text-to-Video](https://arena.ai/leaderboard/text-to-video?rankBy=labs)
- [Arena Image-to-Video](https://arena.ai/leaderboard/image-to-video?rankBy=labs)
