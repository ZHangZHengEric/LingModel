# Grok Imagine Video：统一 API 下的生成、参考、编辑与扩展

更新日期：2026-07-20

## 一句话判断

Grok Imagine Video 1.5 Preview 在 Arena 图生视频 Lab Rank 3，与前两名置信区间重叠。xAI 公开了完整的产品工作流和原生音频能力，但没有公开生成主干、latent 表示和训练方法。

## 榜单与版本

- I2V：`grok-imagine-video-1.5-preview-720p`，1466±5，Lab Rank 3，Preliminary。
- T2V：`grok-imagine-video-720p`，1352±8，SpaceXAI Lab Rank 6。
- 视频编辑：`grok-imagine-video`，1264±8，Lab Rank 4。
- Video 1.5 Fast 可在约 25 秒生成 6 秒 720p 视频；标准 API 支持 1–15 秒。

## 统一工作流

同一 Imagine API 家族覆盖：

```text
纯文字              → Text-to-Video
首帧图片 + 文字      → Image-to-Video
参考图片 + 文字      → Reference-to-Video
原视频 + 修改指令    → Video Editing
原视频 + 后续描述    → Video Extension
```

I2V 和 R2V 的区别很重要：I2V 把图片锁为开头画面；R2V 只借用人物、物体、服装或风格，允许重新构图。

## 生成逻辑

官方确认 Video 1.5 的声音、对白和画面在同一次生成中产生，并强调动作、物理、声音同步和源图保持。API 的异步“提交任务 → 轮询结果”只是服务协议，不是模型内部的两阶段生成结构。

结构上仍然未知：

- 是否采用视频 latent diffusion / flow。
- 音频是与视频共享主干、双流 cross-attention，还是独立头。
- 编辑时是全片重建还是 masked latent inpainting。
- 是否使用多级超分、插帧或隐藏提示词改写。

## 如何训练

xAI 没有发布视频模型训练报告。产品表现表明训练任务至少覆盖生成、首帧动画、参考主体、编辑、扩展和音视频同步，但不能据此确认它们是一次多任务预训练还是多个专用 checkpoint。

如果复现同类工作流，需要构造 `(输入素材, 指令, 目标视频)` 数据，把不同任务编码成明确条件角色；编辑数据还需标记应变化与应保持的区域。这里是通用实现推导，不是 xAI 已披露配方。

## 优势与限制

优势是工作流完整、速度快、I2V 盲选表现强，适合逐镜生成和编辑链。官方限制包括最高 720p、编辑输入最多 8.7 秒、扩展和编辑参数受限，以及输出 URL 临时有效。

研究上最大的限制是网络和数据不透明。它更适合做产品基准，不适合作为训练实现参考。

## 主要资料

- [xAI：Grok Imagine Video 1.5](https://x.ai/news/grok-imagine-video-1-5)
- [xAI：Grok Imagine 1.5 Preview](https://x.ai/news/grok-imagine-1-5)
- [xAI Video Generation API](https://docs.x.ai/developers/model-capabilities/video/generation)
- [xAI：Grok Imagine API](https://x.ai/news/grok-imagine-api)
- [Arena Image-to-Video](https://arena.ai/leaderboard/image-to-video?rankBy=labs)
