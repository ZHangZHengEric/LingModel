"""Data utilities for LingModel pretrain / SFT / post-train.

Supported jsonl schemas (ready for real data):

1) Plain text
   {"text": "..."}

2) Chat / agent (text-only supervision via lm_head)
   {"messages": [{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
   {"prompt":"...","completion":"..."}

3) Multimodal generation targets (optional parallel labels)
   {
     "text": "<|user|>draw a cat<|end_turn|><|assistant|><|image_gen_start|>...",
     "image_token_ids": [12, 45, ...],   # discrete image codes for image_head
     "audio_token_ids": [3, 8, ...]      # discrete audio codes for audio_head
   }

4) Understanding features (optional, injected by collator/runtime)
   {
     "text": "...",
     "vision_features": [[...], ...],   # or path handled upstream
     "audio_features": [[...], ...]
   }

Agent actions / tool calls / coordinates stay inside the text stream.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence


ROLE_TO_ID = {
    "system": 1,
    "user": 2,
    "assistant": 3,
    "tool": 4,
    "observation": 5,
}

MODALITY_TO_ID = {
    "text": 0,
    "image": 1,
    "audio": 2,
    "video": 3,
    "screen": 4,
    "document": 5,
}


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def iter_text_records(paths: Iterable[str]) -> Iterator[str]:
    for item in paths:
        path = Path(item)
        if path.suffix == ".jsonl":
            for record in iter_jsonl(path):
                text = record.get("text") or record.get("content") or record.get("prompt")
                if text:
                    yield str(text)
                elif "messages" in record:
                    yield format_messages(record["messages"])
        else:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        yield line


def format_messages(messages: Sequence[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        if isinstance(content, list):
            # Multimodal message parts: keep text; mark non-text placeholders.
            chunks = []
            for part in content:
                if isinstance(part, str):
                    chunks.append(part)
                elif isinstance(part, dict):
                    ptype = part.get("type", "text")
                    if ptype == "text":
                        chunks.append(str(part.get("text", "")))
                    elif ptype == "image":
                        chunks.append("<|image_start|><|image_end|>")
                    elif ptype == "audio":
                        chunks.append("<|audio_start|><|audio_end|>")
                    else:
                        chunks.append(str(part.get("text", "")))
            content = "".join(chunks)
        parts.append(f"<|{role}|>{content}<|end_turn|>")
    return "".join(parts)


def normalize_record(record: Dict[str, Any], stage: str) -> Dict[str, Any]:
    if "messages" in record:
        text = format_messages(record["messages"])
        train_mask_roles = record.get("train_roles", ["assistant"])
    elif "prompt" in record and "completion" in record:
        text = (
            f"<|user|>{record['prompt']}<|end_turn|>"
            f"<|assistant|>{record['completion']}<|end_turn|>"
        )
        train_mask_roles = ["assistant"]
    else:
        text = str(record.get("text") or record.get("content") or "")
        train_mask_roles = None if stage == "pretrain" else ["assistant"]

    return {
        "text": text,
        "stage": stage,
        "train_mask_roles": train_mask_roles,
        "image_token_ids": record.get("image_token_ids") or record.get("image_labels"),
        "audio_token_ids": record.get("audio_token_ids") or record.get("audio_labels"),
        "video_token_ids": record.get("video_token_ids") or record.get("video_labels"),
        "modality": record.get("modality", "text"),
        "role": record.get("role", "assistant"),
    }


def iter_training_records(paths: Iterable[str], stage: str) -> Iterator[Dict[str, Any]]:
    for item in paths:
        path = Path(item)
        if path.suffix == ".jsonl":
            for record in iter_jsonl(path):
                yield normalize_record(record, stage)
        else:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        yield normalize_record({"text": line}, stage)


def pack_token_ids(
    token_id_batches: Sequence[Sequence[int]],
    block_size: int,
    eos_token_id: Optional[int] = None,
) -> List[List[int]]:
    """Pack documents into fixed blocks.

    Each document is terminated with EOS (if provided) before packing so
    next-token prediction never silently bridges two documents mid-token.
    """
    packed: List[List[int]] = []
    current: List[int] = []
    for ids in token_id_batches:
        seq = list(ids)
        if eos_token_id is not None and (not seq or seq[-1] != eos_token_id):
            seq = seq + [eos_token_id]
        while seq:
            remaining = block_size - len(current)
            if remaining <= 0:
                packed.append(current)
                current = []
                continue
            take = seq[:remaining]
            current.extend(take)
            seq = seq[remaining:]
            if len(current) == block_size:
                packed.append(current)
                current = []
    if current:
        pad_id = 0 if eos_token_id is None else 0
        current = current + [pad_id] * (block_size - len(current))
        packed.append(current)
    return packed


def build_sft_labels(
    input_ids: Sequence[int],
    tokenizer: Any,
    train_roles: Optional[Sequence[str]] = None,
) -> List[int]:
    """Mask labels so only selected role spans are supervised.

    Operates on token ids (not decode→encode) to avoid BPE boundary drift.
    """
    if not train_roles:
        return list(input_ids)

    ids = list(input_ids)
    labels = [-100] * len(ids)
    end_ids = tokenizer.encode("<|end_turn|>", add_special_tokens=False)
    end_id = end_ids[0] if end_ids else None

    for role in train_roles:
        start_ids = tokenizer.encode(f"<|{role}|>", add_special_tokens=False)
        if not start_ids:
            continue
        start_id = start_ids[0]
        i = 0
        while i < len(ids):
            if ids[i] != start_id:
                i += 1
                continue
            content_start = i + 1
            if end_id is None:
                break
            try:
                content_end = ids.index(end_id, content_start)
            except ValueError:
                content_end = len(ids)
            for j in range(content_start, content_end):
                labels[j] = ids[j]
            i = content_end + 1
    if all(x == -100 for x in labels):
        # Do NOT fall back to supervising the full sequence (would train on user
        # prompts). Keep ignore-all so the sample contributes zero text CE.
        return labels
    return labels


def _pad_1d(values: Sequence[int], max_len: int, pad: int) -> List[int]:
    values = list(values)
    if len(values) >= max_len:
        return values[:max_len]
    return values + [pad] * (max_len - len(values))


def collate_causal_batch(
    features: List[Dict[str, Any]],
    pad_token_id: int = 0,
) -> Dict[str, Any]:
    max_len = max(len(f["input_ids"]) for f in features)
    batch: Dict[str, Any] = {
        "input_ids": [],
        "attention_mask": [],
        "labels": [],
    }
    has_image = any(f.get("image_labels") is not None for f in features)
    has_audio = any(f.get("audio_labels") is not None for f in features)
    has_video = any(f.get("video_labels") is not None for f in features)
    if has_image:
        batch["image_labels"] = []
    if has_audio:
        batch["audio_labels"] = []
    if has_video:
        batch["video_labels"] = []

    for feature in features:
        length = len(feature["input_ids"])
        pad = max_len - length
        batch["input_ids"].append(list(feature["input_ids"]) + [pad_token_id] * pad)
        batch["attention_mask"].append([1] * length + [0] * pad)
        labels = feature.get("labels", feature["input_ids"])
        batch["labels"].append(list(labels) + [-100] * pad)
        if has_image:
            img = feature.get("image_labels")
            batch["image_labels"].append(
                _pad_1d(img if img is not None else [], max_len, -100)
            )
        if has_audio:
            aud = feature.get("audio_labels")
            batch["audio_labels"].append(
                _pad_1d(aud if aud is not None else [], max_len, -100)
            )
        if has_video:
            vid = feature.get("video_labels")
            batch["video_labels"].append(
                _pad_1d(vid if vid is not None else [], max_len, -100)
            )

    try:
        import torch

        return {k: torch.tensor(v) for k, v in batch.items()}
    except ImportError:
        return batch
