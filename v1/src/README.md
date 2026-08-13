# V1 source

独立 Python package 为 `ling_v1`，不 import `v2/src`。

- `config.py`：严格、版本化配置。
- `data/`：统一 manifest、图像处理、尺寸 bucket 与 task-homogeneous sampler。
- `models/`：非对称 VAE、semantic encoder、LLM adapter、LoRA 和一步生成器。
- `training/`：DDP、loss、checkpoint 与三阶段 Trainer。
- `cli/`：train/generate/evaluate/validate-data 入口。
