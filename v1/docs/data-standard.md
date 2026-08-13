# LingModel V1 统一数据标准

三个训练阶段只使用一种版本化 JSONL 容器。阶段通过字段是否存在来选择监督，不创建 VAE、Base、SFT 三套互不兼容的数据格式。

## Schema v1

```json
{
  "schema_version": 1,
  "id": "edit-000001",
  "task": "editing",
  "split": "train",
  "messages": [
    {"role": "user", "text": "把天空变暗", "images": [0]}
  ],
  "input_images": [
    {"path": "images/source.jpg", "role": "source"}
  ],
  "target_image": {"path": "images/target.jpg", "role": "target"},
  "target_text": null,
  "width": 1024,
  "height": 768,
  "metadata": {"dataset": "example", "license": "internal"}
}
```

`target_image` 与 `target_text` 都是训练监督，不属于推理输入；单条记录必须二选一，不能同时提供。`task` 仅用于采样、统计和评测，不能序列化为 task-mode token。

`messages[].images` 是 `input_images` 的零基索引。Serializer 会在该条消息文字之前插入对应图片的 semantic/source-latent block，从而真实保留 image/text/image 的交错顺序；每张输入图片在一条记录中最多显式插入一次。省略该字段时，为兼容简单数据，所有输入图片会追加到文字上下文之后。

## Task 与最小字段

| task | input_images | target_image | target_text |
| --- | --- | --- | --- |
| `reconstruction` | 可选 | 必须 | 可选 |
| `text` | 无 | 无 | 必须 |
| `understanding` | 必须 | 无 | 必须 |
| `generation` | 无 | 必须 | 可选 |
| `editing` | 必须 | 必须 | 可选 |
| `completion` | 必须，空洞已画在图片中 | 必须 | 可选 |
| `multi_reference` | 必须 | 必须 | 可选 |
| `interleaved` | 可选 | 图片或文字至少一个 | 可选 |

V1 不接受 mask、target geometry、knownness、target latent 或随机噪声字段。

## 阶段选择

- Stage 1 VAE：读取任何具有 `target_image` 的记录，只使用目标图片。
- Stage 2 Base：混合 text、understanding、generation、reconstruction/interleaved 数据。
- Stage 3 SFT：增加 editing、completion、multi_reference，并回放 Stage 2 数据。

图片路径相对于 `data_root`。训练前必须运行 `ling-v1-validate-data`，验证 schema、唯一 ID、任务必需字段和文件存在性。

## Stage 1 图片目录转 Manifest

VAE 是无标注重建训练，不需要 caption。目录扫描工具只把原图作为 `target_image`：

```json
{"id":"image-000001","task":"reconstruction","target_image":"images/a.webp"}
```

这是手工索引所需的全部字段。图片可以在任意子目录，也可以使用绝对路径；训练只认索引，
不会依赖文件夹命名或重新扫描图片目录。自动扫描命令只是生成这份索引的便捷工具：

```bash
ling-v1-prepare-vae-data \
  --image-dir /datasets/photos \
  --image-dir /datasets/illustrations \
  --data-root /datasets \
  --output data/vae.jsonl
```

同一文件内容的划分由 SHA256 确定，因此重新扫描或改变文件遍历顺序不会造成 train/validation
漂移。默认将 1% 样本分到 validation；大规模正式数据还需要额外完成感知去重、清晰度、
压缩伪影、水印、NSFW 和许可证治理。
