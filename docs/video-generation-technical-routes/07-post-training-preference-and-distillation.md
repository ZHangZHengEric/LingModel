# 07｜后训练、偏好对齐与蒸馏

## 1. 预训练 loss 不等于人类喜欢

Diffusion/flow loss 衡量预测噪声或速度的误差。它不会直接告诉模型：

- 手指畸形比背景少一片叶子更严重。
- 大运动比“几乎不动但不出错”更好。
- 镜头要符合指令，而不是只生成漂亮画面。
- 对白、口型与音效要同步。

所以头部模型在预训练后还要做任务 SFT、偏好优化与推理蒸馏。

## 2. 高质量 SFT

SFT 数据量通常远小于预训练，但质量、caption 和任务覆盖更高。目标包括：

- 提示词中每个主体与动作都出现。
- 镜头、景别、风格和时间顺序可控。
- I2V 既保持首帧又产生足够运动。
- 编辑只改指定内容。
- 多镜头主体和声音保持一致。

概念平衡很重要，否则高质量数据会集中在人物特写、慢镜和商业美学，模型不擅长普通生活与复杂物理。

## 3. 视频奖励模型

奖励可来自人类 pairwise preference 或自动模型。常拆成多个维度：

- visual quality / aesthetic。
- text-video alignment。
- motion magnitude 与 motion naturalness。
- identity consistency。
- temporal flicker / geometry。
- physics 与 interaction。
- audio quality / AV sync。
- safety 与 watermark compliance。

单一总分容易被钻空子。例如审美奖励过强会让模型输出静态、柔焦、电影色调的视频来规避运动错误。

## 4. RLHF 与直接偏好优化

Seedance 1.0 明确使用视频专用 RLHF 和多维奖励；SkyReels V2 使用 motion-specific RL 处理动态伪影。一般流程是：

1. 对同一条件采样多个视频。
2. 人类或 reward model 排序。
3. 更新生成模型，提高优选样本概率或降低其 diffusion loss。
4. 加 KL/参考约束，避免画质和多样性塌缩。

视频 RL 很昂贵，因为每个 rollout 都要多步生成整段视频。实际系统常混合离线偏好、reward-weighted SFT、低分辨率 rollout 与少量在线 RL。

## 5. CFG 蒸馏

标准 CFG 每一步要跑有条件和无条件两次。Guidance distillation 让学生一次 forward 逼近组合后的方向，直接把计算减半。

代价是引导强度可能被固化，用户难以自由调 CFG，且教师的过饱和或僵硬也会被学入学生。

## 6. Step distillation

教师用 30–50 步生成，学生学习跨越大时间区间，降到 4–8 步。方法可基于 consistency、progressive distillation、adversarial diffusion distillation 或 trajectory matching。

HunyuanVideo 1.5 提供 CFG/step-distilled checkpoint；LTX-2.3 提供少步 sigma 的蒸馏 pipeline；Seedance 1.0 报告多阶段蒸馏与系统优化获得约 10× 加速。

少步版必须独立评估，不能把基础模型榜单分数直接当成 Fast/Turbo 版本质量。

## 7. Best-of-N 与 test-time compute

生成多个候选再用 VLM/reward model 选择可提高成功率，但成本按 N 增长。更进一步的系统会：

- 先规划分镜和 prompt。
- 低清生成多个候选。
- 只对优胜候选做高清重采样、超分和局部修复。
- 失败镜头单独 retake。

这类推理编排常比把基础模型再放大一点更符合影视生产，但榜单未必披露隐藏采样次数。

## 资料

- [Seedance 1.0](https://arxiv.org/abs/2506.09113)
- [SkyReels V2](https://arxiv.org/abs/2504.13074)
- [HunyuanVideo 1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- [LTX-2 官方仓库](https://github.com/Lightricks/LTX-2)
