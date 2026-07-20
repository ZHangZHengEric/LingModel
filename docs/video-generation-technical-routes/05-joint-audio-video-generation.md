# 05｜音视频联合生成：串联、共享与双流

## 1. 三条主要路线

### A. 先视频，后音频

```text
Text → Video Model → silent video → Video-to-Audio → soundtrack
```

优点是可以复用成熟 T2V；缺点是声音只能追随已经固定的画面，无法反过来影响嘴型、舞蹈节奏和动作时长。

Movie Gen 早期研究的 Video-to-Audio 就属于高质量后配音路线。

### B. 共享上层条件，分别生成

文字/多模态理解器共享，视频和音频生成器各自输出，再用对齐损失或时间条件协同。工程模块清楚，但若交互只发生在最后，细粒度同步仍弱。

### C. 联合双流

LTX-2 与 SkyReels V4 让视频流和音频流在去噪过程中持续交换信息。视频事件能生成对应声音，音频节拍也能影响视觉动作。

## 2. 为什么不一定共用一个 VAE

视频是 3D 时空信号，音频更适合波形、mel 或 1D codec token。强行共享 latent 会让位置和压缩目标冲突。

LTX-2 选择：

- Video VAE：3D latent、3D RoPE。
- Audio VAE：mel latent、1D RoPE、vocoder。
- Cross-attention：只用时间 RoPE 对齐事件。

这是“表示分开、概率联合”。统一模型不要求底层表示完全相同。

## 3. 双流 block 怎样工作

以 LTX-2 为例：

```text
Video Self-Attn         Audio Self-Attn
       ↓                       ↓
Video↔Text Cross-Attn   Audio↔Text Cross-Attn
       ↓                       ↓
       Video ↔ Audio Cross-Attn
       ↓                       ↓
Video FFN               Audio FFN
```

cross-modality AdaLN 让一个模态的隐藏状态调制另一个模态，并处理两种 latent 可能使用不同噪声时间或时间采样率的问题。

## 4. 训练数据和损失

联合训练样本至少需要 `(video, audio, caption)`，还应标注对白、说话人、音效、音乐、环境和时间事件。常见目标：

- 视频 diffusion/flow loss。
- 音频 diffusion/flow 或 codec loss。
- 音视频同步/对齐损失。
- 文本-视频、文本-音频条件一致性。
- 对白内容与音素/嘴型奖励。

若大量训练视频的声音被替换、延迟或后期混音，模型会学到错误同步。数据 pipeline 必须检测 A/V offset、静音、低质配音和版权受限音乐。

## 5. 时间分辨率对齐

24 FPS 视频每帧约 41.7 ms；音频采样率可能是 24 kHz。音频 VAE 会强压缩成更低频率 token，再把两种 token 映射到连续时间坐标。跨模态 attention 使用时间位置而非 token index，才能处理不同采样密度。

## 6. Modality-aware CFG

可以分别计算：无条件、仅文本、文本+视频、文本+音频的预测，再调节每种引导强度。这样能在画面质量、对白准确、声音丰富和同步之间取舍。过强音频引导可能让画面为匹配声音产生不自然动作。

## 7. 评估

不能只听“有没有声音”。至少要分开看：

- 视频质量与运动。
- 音频清晰度、环境感和音乐质量。
- 文本-视频、文本-音频一致性。
- 事件同步、口型同步和说话人一致性。
- 声音是否在镜头切换后保持空间和情绪连续。

Artificial Analysis 把带音频与无声榜分开，正是因为声音会显著改变人类整体偏好。

## 资料

- [LTX-2](https://arxiv.org/abs/2601.03233)
- [SkyReels V4](https://arxiv.org/abs/2602.21818)
- [Movie Gen](https://ai.meta.com/research/publications/movie-gen-a-cast-of-media-foundation-models/)
- [Artificial Analysis 视频评测方法](https://artificialanalysis.ai/video/methodology)
