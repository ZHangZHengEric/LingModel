# 04｜条件控制与生成、参考、编辑任务统一

## 1. 五种常见任务

| 任务 | 已知内容 | 需要生成的内容 |
|---|---|---|
| T2V | 文字 | 全部视频 |
| I2V | 文字 + 首帧 | 后续帧 |
| First/Last Frame | 文字 + 两端帧 | 中间运动 |
| Reference-to-Video | 文字 + 主体/风格参考 | 新构图与新动作 |
| Video Edit/Extend | 原视频 + 指令/mask | 指定区域或后续时段 |

## 2. 最统一的看法：条件 inpainting

把目标视频 latent 看成一个时空画布，`mask=1` 的区域需要生成，`mask=0` 的区域已知：

```text
T2V:              mask 全 1
I2V:              第 0 帧 mask 为 0
首尾帧:           第 0 帧和最后一帧 mask 为 0
视频扩展:          已有前缀 mask 为 0
局部编辑:          只让局部时空区域 mask 为 1
```

SkyReels V4 用 channel concatenation 把 noisy target、known video 和 mask 送入同一视频 branch。统一主干仍可为不同任务加 task token、adapter 或不同数据比例。

## 3. 首帧与参考图不是一回事

首帧要求生成从该构图继续，强约束像素位置。参考图只规定“谁、什么、哪种风格”，允许主体出现在新场景与新镜头中。混淆二者会导致参考图总被复制成开场画面。

Reference-to-Video 常需要：

- 视觉编码器提取 identity/style token。
- 明确的素材角色标签。
- 主体裁剪、全图和多角度共同训练。
- 对比/身份损失或偏好奖励，避免人物漂移。

## 4. 动作、镜头与结构控制

参考视频可以分解为不同信号：

- optical flow / trajectory：运动方向和速度。
- pose / face landmarks：人体表演。
- depth / camera pose：三维结构和运镜。
- segmentation / mask：局部对象与编辑区域。
- 原视频 latent：保留所有内容，再用文字修改。

通用模型可把控制信号当额外 token、并行 control branch、channel concatenation 或 LoRA 适配器。LTX 的 IC-LoRA 把控制画布作为额外 attention token，用小适配器学习不同控制。

## 5. 编辑为什么比生成难

编辑有两个相反目标：改得足够明显，同时不碰未指定内容。只优化指令遵循会重画整段；只优化重建会忽略修改。

训练数据通常是 `(源视频, 编辑指令, 目标视频, 可选 mask)`。还要随机覆盖：局部物体、全局风格、动作变化、背景替换、插入/删除、时间区间 retake。

## 6. 多任务训练

一种实际配方：

1. 用 T2V 学最广的视觉与运动分布。
2. 混入 I2V，让模型学首帧条件与大运动。
3. 加首尾帧、参考主体和视频扩展。
4. 最后用高质量编辑三元组训练精确保持。
5. 通过 task-balanced sampling 防止大量 T2V 淹没稀缺编辑数据。

若从一开始把所有任务等比例混合，模型可能在每项都“懂一点”却没有一项足够可靠；课程和任务采样很重要。

## 资料

- [SkyReels V4](https://arxiv.org/abs/2602.21818)
- [Gemini Omni API](https://ai.google.dev/gemini-api/docs/omni)
- [xAI Video Generation API](https://docs.x.ai/developers/model-capabilities/video/generation)
- [LTX-2 Pipelines](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-pipelines/README.md)
