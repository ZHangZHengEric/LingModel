# 本地工作区布局

Eric ZZ 本地推荐把 **Sage**、**ling**（本仓库）、**ling-data**（下载数据与训练产出）放在**同一父目录**下，三者同级，互不嵌套。

## 目录结构

```text
~/dev/                         # 任意父目录，示例
├── Sage/                      # git clone ZHangZHengEric/Sage
├── ling/                      # git clone zhangzhengeric/lingmodel（建议目录名 ling）
└── ling-data/                 # 下载数据、tokenizer、checkpoint（不进 git）
    ├── tier0/                 # Smoke 数据（见 early-data-plan Tier 0）
    │   ├── manifests/
    │   ├── raw/
    │   ├── features/
    │   └── codes/
    ├── tier1/                 # 结构预验证数据（Tier 1）
    ├── tokenizer/             # train_tokenizer 输出
    └── outputs/               # train.py checkpoint / tensorboard
```

## 克隆命令

```bash
mkdir -p ~/dev && cd ~/dev

git clone https://github.com/ZHangZHengEric/Sage.git
git clone https://github.com/zhangzhengeric/lingmodel.git ling

# 初始化数据目录（在 ling 仓库内执行）
cd ling
./scripts/init_local_data.sh
```

`init_local_data.sh` 会在 **ling 仓库的上一级** 创建 `ling-data/`，不会把大文件放进 `ling/` 或 `Sage/`。

## 环境变量（可选）

复制示例并按需修改：

```bash
cp configs/local/paths.example.env ~/dev/ling-data/.env
source ~/dev/ling-data/.env
```

| 变量 | 含义 | 默认（相对 ling 仓库根） |
|---|---|---|
| `LING_DATA_ROOT` | 数据根目录 | `../ling-data` |
| `LING_TOKENIZER_DIR` | tokenizer 输出 | `../ling-data/tokenizer/ling-v0` |
| `LING_OUTPUT_DIR` | 训练 checkpoint | `../ling-data/outputs` |

## 训练示例

在 `ling/` 仓库内：

```bash
pip install -e ".[dev,perc,monitor]"
source ../ling-data/.env   # 若已配置

PYTHONPATH=src python scripts/train.py \
  --stage pretrain \
  --model-config configs/model/ling_40m.json \
  --tokenizer "${LING_TOKENIZER_DIR:-../ling-data/tokenizer/ling-v0}" \
  --data-root "${LING_DATA_ROOT:-../ling-data}/tier0" \
  --mixture-config "${LING_DATA_ROOT:-../ling-data}/tier0/mixture.json" \
  --train-config configs/train/pretrain.json \
  --output-dir "${LING_OUTPUT_DIR:-../ling-data/outputs}/ling-40m-mm" \
  --report-to tensorboard
```

## 原则

1. **代码仓与数据分离**：`Sage/`、`ling/` 只放源码；HF/开放数据集下载到 `ling-data/`。
2. **路径相对 ling 仓库**：manifest 内路径相对 `--data-root`（通常为 `../ling-data/tier0`）。
3. **不要**把 `ling-data` 放在 `Sage/` 或 `ling/` 内部，避免混仓、误提交大文件。

数据落盘格式见 [data-layout.md](data-layout.md)；早期数据来源见 [early-data-plan.md](early-data-plan.md)。
