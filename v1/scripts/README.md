# V1 scripts

- `train.py`：与 `ling-v1-train` 等价。
- `generate.py`：文生图、编辑、补全和多参考推理。
- `evaluate.py`：VAE/完整模型 PSNR、SSIM 和延迟。
- `validate_data.py`：schema、文件和可选 SHA256 校验。
- `prepare_vae_data.py`：扫描图片目录，基础过滤、文件级去重并生成 Stage 1 manifest。
- `create_smoke_data.py`：生成完整 task 覆盖的确定性 tiny manifest。
- `smoke_test.py`：Stage 1→2→3→推理端到端验证。
