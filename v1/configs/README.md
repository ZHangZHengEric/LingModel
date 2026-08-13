# V1 configs

- `model/vae_f8c16_asymmetric.json`：生产质量基线，149.8M 非对称 VAE、HF LLM/SigLIP、LoRA 与一步 generator。
- `model/tiny_test.json`：只用于 CPU/MPS 单元测试与 smoke test。
- `train/{vae,base,sft}.json`：可叠加的阶段训练参数。
- `distributed/deepspeed_zero{2,3}.json`：直接传给 Transformers Trainer 的 DeepSpeed 模板。

模型配置是完整 schema；`--train-config` 是只覆盖 `TrainConfig` 的部分 JSON。
