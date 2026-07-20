# 03｜时空 Transformer 与注意力路线

## 1. 为什么注意力是主要瓶颈

视频 token 数同时随帧数和分辨率增长。全注意力成本约 `O(N²)`；时长翻倍不只多一倍 token，还会让注意力矩阵约增至四倍。

例如 latent 网格为 `T'=16, H'=45, W'=80` 时已有 57,600 token，单层完整 attention matrix 无法朴素存储。

## 2. 四类主要设计

### A. 全时空注意力

所有 token 两两相见，表达力最强，能直接关联远距离帧和空间位置。HunyuanVideo 早期模型采用 full attention，并依赖 sequence parallel、FlashAttention 与大量算力。

### B. 空间/时间分解注意力

先让同一帧内做 spatial attention，再让同一空间位置跨帧做 temporal attention。复杂度更低，但相机移动后“同一像素位置”不再对应同一物体，跨轴信息要多层才能传播。

### C. Window / Tile Attention

只在局部时空窗口内注意，窗口随层滑动或交错。W.A.L.T 使用适合联合图片/视频的 window attention。局部运动高效，但长距离对象重现依赖跨窗口信息交换。

### D. 稀疏和选择性注意力

按相似度、运动或 block 重要性选择少量 KV。HunyuanVideo 1.5 的 SSTA 结合 selective 与 sliding tile attention，跳过冗余时空 KV block。

## 3. Dual-stream、single-stream 与 MMDiT

### Dual-stream → single-stream

HunyuanVideo 先让文本和视频各自处理，再拼成一个序列做联合 attention。前段保留模态专长，后段深度融合。

### MMDiT

文本、视频、音频有独立投影/FFN，但在注意力中交换信息。SkyReels V4 使用分别生成视频与音频的双 branch MMDiT。

### 音视频非对称双流

LTX-2 的 14B 视频流和 5B 音频流宽度不同，每层用双向 cross-attention 对齐。它不是把音频 token 塞进视频 3D 网格，而是承认两种信号的信息密度与位置结构不同。

## 4. 位置编码

- 3D RoPE：分别编码时间、高度、宽度。
- 1D temporal RoPE：用于音频或音视频交互，只关心事件发生时间。
- FPS/duration embedding：告诉模型相邻帧代表多长真实时间。
- 可变分辨率位置缩放：使同一模型适配横屏、竖屏和不同尺寸。

如果训练时不显式提供 FPS，同样 16 帧既可能是一秒慢动作，也可能是半秒快速动作，运动尺度会混淆。

## 5. Causal 与双向生成

整段 diffusion 通常是双向的：生成第 5 帧时能同时参考第 4 和第 6 帧的当前 noisy state。它有利于整段一致性，但不天然支持流式无限生成。

自回归或 diffusion forcing 可以因果地产生后续 chunk，更适合延长；代价是误差会随 chunk 累积，需要重叠窗口、anchor frame 或 memory 状态。

## 6. 并行如何切序列

Sequence/context parallel 把时空 token 分到多卡：

- Ulysses 在 attention head/sequence 维通信。
- Ring Attention 让 KV block 环形流动。
- FSDP/ZeRO 分片参数、梯度和优化器状态。
- Tensor parallel 切大矩阵。

视频训练的难点不只是 FLOPs，还包括 attention 的 all-to-all 通信、VAE 编码吞吐和不同分辨率 batch 的负载不均。

## 资料

- [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo)
- [HunyuanVideo 1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- [LTX-2](https://arxiv.org/abs/2601.03233)
- [W.A.L.T](https://research.google/pubs/photorealistic-video-generation-with-diffusion-models/)
