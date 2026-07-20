# Gemini Omni Flash：原生多模态视频生成与会话式编辑

更新日期：2026-07-20

## 一句话判断

Gemini Omni Flash 是当前 Arena 文生视频 Lab Rank 第一的闭源系统。官方确认它是原生处理文字、图片、视频和音频的 Transformer，并直接输出带音频视频；但视频 latent、生成目标、解码器和音视频耦合方式没有公开。

## 榜单与产品位置

- Arena T2V：1527±13，Lab Rank 1，仍为 Preliminary。
- Arena I2V：1469±11，Lab Rank 2，仍为 Preliminary。
- Arena 视频编辑：1347±16，Lab Rank 2，仍为 Preliminary。
- API 模型名为 `gemini-omni-flash-preview`，输出 3–10 秒、720p、24 FPS 视频。

## 官方确认的结构

Google 模型卡只给出了架构上层边界：

```text
文字 / 图片 / 音频 / 视频
          ↓
原生多模态 Transformer
          ↓
高分辨率带音频视频
```

可以确认：

1. 这是 Transformer-based model，而不是公开描述为“Gemini 调用一个独立 Veo API”的简单串联。
2. 训练输入覆盖音频、视频、图片和文本；视频与音频使用不同详细度的文字标注。
3. 训练视频经过质量、安全、合规过滤与语义去重。
4. 使用 TPU、JAX 和 ML Pathways 训练。
5. 同一模型表面支持 T2V、I2V、reference-to-video 和会话式视频编辑。

不能从这些信息推出它使用离散视觉 token、扩散、Flow Matching、VAE 或单流/双流音视频 DiT。`Transformer-based` 只说明核心网络家族，不说明生成动力学。

## 生成与编辑逻辑

### 文生视频

输入是场景、镜头、时间线和声音描述。模型直接返回一段带声音视频。API 支持 16:9 与 9:16；时间码提示可以约束镜头在第几秒发生什么。

### 图生视频与参考生成

图片可承担不同角色：

- 第一帧：固定初始构图，再让模型预测后续动态。
- 参考图：只约束人物、物体或风格，不要求成为首帧。
- 草图或运动示意：用作动作、构图或物体轨迹条件。

### 会话式编辑

Interactions API 保存多轮上下文。每轮把前一视频、修改指令和历史状态交给模型，目标是只改变指定部分并保留未编辑内容。产品层表现像“视频状态 + 指令”的条件生成；底层是否重编码整段视频并重新去噪，官方没有披露。

## 如何训练

已公开训练流程只能写到高层：

1. 收集并清洗跨模态的文本、图片、视频、音频数据。
2. 为视频和音频生成多粒度描述，既有全局场景，也包含动作、声音与时间信息。
3. 进行大规模原生多模态预训练，使模型学习输入条件与视听输出的联合关系。
4. 使用后训练、安全过滤和自动红队提升指令遵循与风险控制。
5. 生成内容嵌入 SynthID 水印。

损失函数、采样路径、参数量、训练 token 数、音频与视频是否共享 latent 均未公开。

## 研究价值与局限

它最值得研究的不是一个已知网络模块，而是产品边界：同一模型完成理解、生成、参考和编辑，使“视频模型”更像一个可迭代状态机。局限是结构披露不足，不能用它回答具体的 VAE 压缩率、DiT block 或训练预算问题。

官方列出的已知困难包括复杂运动、编辑中的完全一致性和准确文字。API 目前也不支持视频延长、首尾帧插值和多视频联合参考。

## 主要资料

- [Gemini Omni Flash 模型卡](https://deepmind.google/models/model-cards/gemini-omni-flash/)
- [Gemini Omni Flash API 指南](https://ai.google.dev/gemini-api/docs/omni)
- [Gemini Omni Flash 模型规格](https://ai.google.dev/gemini-api/docs/models/gemini-omni-flash)
- [Google DeepMind：Gemini Omni](https://deepmind.google/models/gemini-omni/)
- [Arena Text-to-Video](https://arena.ai/leaderboard/text-to-video?rankBy=labs)
