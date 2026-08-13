# V1 tests

测试覆盖配置严格性、统一 manifest、V1/V2 隔离、对齐数据增强、可变宽高、VAE 前后向与参数不对称、row-token 协议、LoRA、一步 seed 复现、生成/编辑/纯文本梯度、PatchGAN、自包含 checkpoint 和真实单步训练。

测试只 import `ling_v1`，不依赖 V2 package 或 checkpoint。
