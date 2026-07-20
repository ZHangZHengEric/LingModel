# 03｜DiT、MMDiT 与 Flow Matching

当前高性能开源文生图模型的一条清晰主线是：**用 Transformer 替代 U-Net，并用 Flow Matching / Rectified Flow 学习从噪声到图像的连续运输路径。** Stable Diffusion 3、FLUX、Qwen-Image 都能在这条主线上找到位置，但它们的文本交互方式、VAE 和训练配方并不相同。

## 1. DiT：让 Transformer 成为生成主干

[DiT 论文](https://arxiv.org/abs/2212.09748) 的关键变化，是把潜变量切成 Patch，再交给 Transformer 处理。

```mermaid
flowchart LR
  A["带噪潜变量 zₜ"] --> B["切成 Patch"]
  B --> C["线性映射为 Token"]
  T["时间步 t"] --> D["条件调制"]
  Y["文本或类别条件"] --> D
  C --> E["Transformer Blocks"]
  D --> E
  E --> F["还原 Patch 排列"]
  F --> G["速度、噪声或去噪目标"]
```

### 为什么从 U-Net 换成 Transformer

1. **扩展规律更清晰**：增加深度、宽度和计算量能稳定改善指标，这是 DiT 论文的核心观察。
2. **全局关系更直接**：自注意力允许远距离图像区域交换信息，有利于复杂构图和物体关系。
3. **容易与语言模型融合**：文字本来就是 Token 序列，图像 Patch 也变成 Token 后，能设计联合注意力。
4. **硬件生态成熟**：大模型训练基础设施已经围绕 Transformer 高度优化。

它的代价是注意力开销随 Token 数增长很快。分辨率越高、VAE 压缩率越低，图像 Token 越多，所以高效注意力、分块和并行实现非常重要。

## 2. MMDiT：文字和图像不必共用所有参数

[Stable Diffusion 3](https://arxiv.org/abs/2403.03206) 提出 Multimodal Diffusion Transformer（MMDiT）。文本和图像 Token 使用各自的权重变换，但在注意力中可以双向交换信息。

```mermaid
flowchart TB
  TXT["文本 Token"] --> TB["文本专属 Transformer 参数"]
  IMG["图像 Patch Token"] --> IB["图像专属 Transformer 参数"]
  TB --> JA["Joint Attention<br/>跨模态联合注意力"]
  IB --> JA
  JA --> TO["更新后的文本特征"]
  JA --> IO["更新后的图像特征"]
  TO --> TB
  IO --> IB
```

设计动机是：文字和图像的统计结构不同，强迫两者完全共享参数未必最优；但完全分离又会削弱提示词与画面的绑定。MMDiT 在“模态专用处理”和“跨模态交流”之间折中。

Qwen-Image 的官方技术报告也明确采用 MMDiT，并把 Qwen2.5-VL 的语义编码、VAE 的重建编码和生成主干结合起来，重点加强复杂文字渲染和编辑。

## 3. Flow Matching：学习一张速度地图

扩散常被描述成“预测噪声、逐步去噪”。Flow Matching 换一个视角：在连续时间里，学习一个速度场 $v_\theta(x,t)$，告诉任意中间状态此刻应该朝哪个方向移动。

最简化的直线路径可以写成：

$$x_t=(1-t)\epsilon+t x_0$$

对应条件速度是：

$$v=x_0-\epsilon$$

真实训练会使用更严谨的概率路径和参数化，但直线例子能说明直觉：起点是噪声，终点是真实样本，网络学习沿途每个位置的速度。

```mermaid
flowchart LR
  A["噪声分布 t=0"] -->|"速度场 vθ(x,t)"| B["中间状态"]
  B -->|"ODE 数值积分"| C["更清晰状态"]
  C -->|"继续积分"| D["图像分布 t=1"]
```

推理时求解常微分方程：

$$\frac{dx}{dt}=v_\theta(x,t)$$

## 4. Rectified Flow 为什么强调“直”

如果运输轨迹弯弯绕绕，数值求解器必须走很多小步；如果路径更直，少量大步也能逼近终点。Rectified Flow 的重要设计目标就是得到更容易积分的路径。

```mermaid
flowchart LR
  N1["噪声 A"] -.->|"弯曲路径：需要更多小步"| X1["图片 A"]
  N2["噪声 B"] -->|"更直的路径：更易少步求解"| X2["图片 B"]
```

不过“路径更直”不等于天然一步出图。模型容量、训练数据、求解器误差、条件引导都会影响所需步数；真正的 1–4 步模型通常还需要一致性训练或蒸馏。

## 5. CFG：为什么调高后更听话，也可能更僵

Classifier-Free Guidance 在一次条件预测和一次无条件预测之间做外推：

$$\hat\epsilon_{cfg}=\hat\epsilon_{uncond}+w(\hat\epsilon_{cond}-\hat\epsilon_{uncond})$$

$w$ 越大，模型越强调提示词带来的变化，通常更贴提示词；过大则可能导致颜色过饱和、细节发硬、构图多样性下降。传统 CFG 还常需要两次前向计算，所以新模型会通过 guidance distillation 把这种效果蒸馏进一次前向。

## 6. 主流模型怎样使用这条路线

| 模型 | 公开确认的结构 | 说明 |
|---|---|---|
| Stable Diffusion 3 | MMDiT + Rectified Flow + 潜空间 | 文本和图像采用不同权重并联合注意 |
| FLUX.1-dev | 12B Rectified Flow Transformer | 官方模型卡称其为 guidance-distilled |
| FLUX.2-dev | 32B Flow Matching Transformer | 支持生成及单图/多参考图编辑 |
| Qwen-Image | Qwen2.5-VL 编码 + VAE + MMDiT | 强调复杂文字渲染与统一编辑 |
| Cosmos 3 | 自回归推理 + Diffusion Transformer | 属于混合系统，生成阶段使用连续去噪 |
| MAI-Image-2 | Diffusion + Flow Matching | 微软公开了大类，主干与压缩器细节未充分披露 |

## 7. 优势与劣势

### 优势

- Transformer 容易扩大模型和训练规模。
- 联合注意力能加强文字、参考图与输出区域之间的对应。
- Flow/Rectified Flow 的连续路径适合高效 ODE 求解。
- 同一主干较容易统一文生图、图生图和多参考编辑。

### 劣势

- 高分辨率图像 Token 很多，注意力显存和计算压力大。
- 训练大型 DiT 需要大量数据、集群和优化经验。
- 若仍使用 VAE，文字和超细节仍受压缩瓶颈影响。
- “Flow Matching”只是目标家族，不能单凭标签判断实际速度和质量。

## 8. 设计逻辑总结

U-Net 时代解决的是“怎样经济地在图像上去噪”；DiT + Flow 时代进一步解决“怎样让网络随规模扩展、让文字和图像深度交流、让从噪声到图片的路径更容易求解”。这也是为什么它成为当前开放模型中最主流的高质量路线。

## 资料

- [DiT](https://arxiv.org/abs/2212.09748)
- [Flow Matching](https://arxiv.org/abs/2210.02747)
- [Stable Diffusion 3](https://arxiv.org/abs/2403.03206)
- [FLUX.1 官方模型卡](https://github.com/black-forest-labs/flux/blob/main/model_cards/FLUX.1-dev.md)
- [FLUX.2 官方仓库](https://github.com/black-forest-labs/flux2)
- [Qwen-Image Technical Report](https://arxiv.org/abs/2508.02324)
