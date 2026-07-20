# 08｜长视频、多镜头与“世界模型”

## 1. 为什么 5 秒容易，1 分钟难

长视频同时扩大三个问题：

- token 与注意力成本持续增长。
- 小的身份、几何和颜色误差不断累积。
- 故事需要跨镜头记住人物、道具、地点和因果状态。

把 12 个独立 5 秒 clip 拼起来不会自动变成一致的一分钟故事。

## 2. 三类长视频方法

### 整段一次生成

一个超长时空网格全局去噪，前后文可以直接交互，一致性最好但成本最高。Movie Gen 的 30B 模型用 73K video token 生成 16 秒 16 FPS；Sora 报告展示过最长一分钟，但未公开实现与成本。

### Chunk autoregression / extension

每次给前一段或最后若干帧，生成下一段：

```text
chunk 1 → context tail → chunk 2 → context tail → chunk 3
```

优点是长度可扩展；缺点是早期错误不可回看，人物会慢慢漂移。需要重叠窗口、anchor frame、reference identity 和周期性重采样。

### Diffusion forcing

训练时让不同时间位置处于不同噪声水平，使模型学会在部分历史较干净、未来较噪的情况下预测。SkyReels V2 用 non-decreasing noise schedule 缩小长视频搜索空间。

## 3. 多镜头不是长单镜头

多镜头需要学会切镜语法：全景 → 中景 → 特写、正反打、时间跳跃和场景转换。每次切镜像分布突变，普通 temporal smoothness 反而会阻止合理切换。

训练应显式保留 shot boundary 和镜头级 caption，并把“主体一致、画面不连续”视为正确样本。Seedance 家族强调原生 multi-shot；SkyReels V4 也把多镜头作为目标能力。

## 4. 保持状态的层级

长视频至少要记住：

- identity：人和物的外观。
- geometry：场景布局和相机所在位置。
- inventory：物体是否被拿走、打碎、吃掉。
- dynamics：速度、姿态和未完成动作。
- narrative：角色目标、镜头计划和情绪。
- audio：说话人音色、音乐主题和空间环境。

单一视频 latent 很难承担全部记忆。产品系统往往把角色参考、分镜表、场景图、文本状态和上一 clip 共同作为条件。

## 5. 视频模型为什么被称为世界模拟器

大规模模型为了预测后续视觉，需要隐式学习物体、遮挡、三维视角和部分因果。Sora 报告观察到对象持久性、动态相机和简单交互等涌现能力。

但它优化的是训练视频分布，不是显式物理方程。模型可以生成“看起来像真的”运动，却在碰撞、数量守恒、物体状态或隐藏空间上出错。世界模型能力应通过干预、长时 rollout 和反事实任务评估，而不只看片段美感。

## 6. 实际长片工作流

今天更可靠的方法是分层生成：

1. LLM/导演 Agent 生成故事、角色设定与 shot list。
2. 每个镜头保存首尾帧、角色参考、场景参考和声音计划。
3. I2V/R2V 逐镜生成多个候选。
4. 用 VLM/reward model 选择并局部 retake。
5. 剪辑、过渡、配乐、对白和颜色统一。

这不是端到端模型不够“优雅”，而是把长时一致性转化为可检查、可重做的生产状态。

## 资料

- [Sora 技术报告](https://openai.com/index/video-generation-models-as-world-simulators/)
- [Movie Gen](https://ai.meta.com/research/publications/movie-gen-a-cast-of-media-foundation-models/)
- [SkyReels V2](https://arxiv.org/abs/2504.13074)
- [VideoPoet](https://sites.research.google/videopoet/)
