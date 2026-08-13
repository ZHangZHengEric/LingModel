"""Efficient multimodal dataset and loaders for LingModel.

Canonical data organization: ``docs/data-layout.md``.

Key behavior
------------
- Manifest jsonl holds text + relative paths; heavy tensors live as ``.pt/.npy``.
- Spans are optional. Prefer ``<|image_start|>...<|image_end|>`` (and audio/video /
  image_gen markers). If the gap is shorter than the feature/code length, the
  dataset auto-inserts pad slots between markers so injection/supervision align.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from .data import (
    MODALITY_TO_ID,
    ROLE_TO_ID,
    build_sft_labels,
    format_messages,
    normalize_record,
)


PathLike = Union[str, Path]


def resolve_under_root(root: Path, value: PathLike) -> Path:
    """Resolve a path that may be absolute, cwd-relative, or data-root-relative.

    Avoids double-joining when callers pass ``data_root / relative`` while also
    setting ``data_root`` (e.g. ``examples/mm_data/manifests/...`` + root
    ``examples/mm_data``).
    """
    path = Path(value)
    root = Path(root)
    if path.is_absolute():
        return path
    # Already rooted / cwd-relative and present: do not prefix again.
    if path.exists():
        return path
    # Strip accidental ``root/`` prefix from a relative path.
    root_parts = root.parts
    if root_parts and path.parts[: len(root_parts)] == root_parts:
        stripped = Path(*path.parts[len(root_parts) :]) if len(path.parts) > len(root_parts) else Path(".")
        under = root / stripped
        if under.exists() or not path.exists():
            return under
    under_root = root / path
    if under_root.exists():
        return under_root
    return under_root


def _as_path(root: Path, value: Optional[str]) -> Optional[Path]:
    if not value:
        return None
    return resolve_under_root(root, value)


def load_tensor_file(path: Path):
    """Load .pt / .npy feature or code tensors."""
    import torch
    import numpy as np

    if path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu")
    elif path.suffix == ".npy":
        obj = torch.from_numpy(np.load(path))
    else:
        raise ValueError(f"Unsupported tensor file: {path}")
    if isinstance(obj, dict):
        return obj
    if not torch.is_tensor(obj):
        obj = torch.as_tensor(obj)
    return obj


def _to_float_features(obj) -> Tuple[Any, Optional[Any], Optional[Any], Optional[Any]]:
    """Normalize loaded object to (features, grid_h, grid_w, frame_ids).

    ``grid_h`` / ``grid_w`` may be:
    - per-token index tensors of length N
    - scalar grid size (H, W) which is expanded to raster indices
    """
    import torch

    if isinstance(obj, dict):
        feats = obj.get("features")
        if feats is None:
            feats = obj.get("x")
        if feats is None:
            feats = obj.get("data")
        if feats is None:
            raise ValueError(f"feature dict missing features/x/data keys: {list(obj.keys())}")
        feats_t = torch.as_tensor(feats).float()
        grid_h, grid_w = _expand_grid_meta(obj.get("grid_h"), obj.get("grid_w"), feats_t)
        return feats_t, grid_h, grid_w, obj.get("frame_ids")
    return torch.as_tensor(obj).float(), None, None, None


def _expand_grid_meta(grid_h, grid_w, feats):
    """Turn scalar (H,W) grid size into per-token row/col ids when needed."""
    import torch

    if grid_h is None or grid_w is None:
        return grid_h, grid_w
    if feats.dim() == 1:
        n = 1
    elif feats.dim() == 2:
        n = int(feats.shape[0])
    elif feats.dim() == 3:
        n = int(feats.shape[0] * feats.shape[1])
    else:
        n = int(feats.reshape(-1, feats.shape[-1]).shape[0])
    gh = torch.as_tensor(grid_h).long().view(-1)
    gw = torch.as_tensor(grid_w).long().view(-1)
    if gh.numel() == 1 and gw.numel() == 1 and n > 1:
        h, w = int(gh.item()), int(gw.item())
        if h > 0 and w > 0:
            idx = torch.arange(n)
            return idx // w, idx % w
    if gh.numel() == n and gw.numel() == n:
        return gh, gw
    return gh, gw


def _to_long_codes(obj) -> Any:
    import torch

    if isinstance(obj, dict):
        codes = obj.get("codes")
        if codes is None:
            codes = obj.get("token_ids")
        if codes is None:
            codes = obj.get("data")
        if codes is None:
            raise ValueError(f"codes dict missing codes/token_ids/data keys: {list(obj.keys())}")
        t = torch.as_tensor(codes).long()
    else:
        t = torch.as_tensor(obj).long()
    if t.dim() > 1:
        # Residual-VQ [N, Q] -> use first quantizer for LM head by default.
        t = t[..., 0]
    return t.view(-1)


@dataclass
class MixtureSpec:
    """Weighted mixture over manifest files."""

    paths: List[str]
    weights: Optional[List[float]] = None

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], data_root: Path) -> "MixtureSpec":
        if "mixture" in cfg:
            items = cfg["mixture"]
            # Keep paths relative to data_root; Dataset resolves them.
            paths = [str(x["path"]) for x in items]
            weights = [float(x.get("weight", 1.0)) for x in items]
            return cls(paths=paths, weights=weights)
        files = cfg.get("train_files") or cfg.get("files") or []
        return cls(paths=[str(f) for f in files], weights=None)


class LingMultimodalDataset:
    """Map-style dataset: tokenize text, lazily load feature/code tensors.

    Designed for HF Trainer / PyTorch DataLoader. Heavy IO happens in
    __getitem__ so workers can parallelize.
    """

    def __init__(
        self,
        manifests: Sequence[PathLike],
        tokenizer: Any,
        data_root: PathLike = ".",
        stage: str = "pretrain",
        block_size: int = 2048,
        weights: Optional[Sequence[float]] = None,
        seed: int = 42,
        max_samples: Optional[int] = None,
        prefer_online_media: bool = True,
        image_patch_size: int = 8,
        max_image_side: int = 0,
        max_image_slots: int = 10000,
        audio_frame_dim: int = 80,
        max_audio_frames: int = 256,
        skip_discrete_codes: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.data_root = Path(data_root)
        self.stage = stage
        self.block_size = block_size
        self.seed = seed
        self.prefer_online_media = prefer_online_media
        self.image_patch_size = image_patch_size
        self.max_image_side = max_image_side
        self.max_image_slots = max_image_slots
        self.audio_frame_dim = audio_frame_dim
        self.max_audio_frames = int(max_audio_frames)
        self.skip_discrete_codes = skip_discrete_codes
        self.records: List[Dict[str, Any]] = []
        self.source_ids: List[int] = []
        for src_i, manifest in enumerate(manifests):
            path = resolve_under_root(self.data_root, manifest)
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    raw = json.loads(line)
                    rec = normalize_record(raw, stage=stage)
                    # Keep multimodal paths / spans from raw.
                    for key in (
                        "id",
                        "image_feature",
                        "audio_feature",
                        "video_feature",
                        "image_path",
                        "image_paths",
                        "audio_path",
                        "audio_paths",
                        "video_path",
                        "image_gen_path",
                        "image_gen_paths",
                        "audio_gen_path",
                        "audio_gen_paths",
                        "video_gen_path",
                        "image_codes",
                        "audio_codes",
                        "video_codes",
                        "image_span",
                        "audio_span",
                        "video_span",
                        "image_gen_span",
                        "audio_gen_span",
                        "video_gen_span",
                        "modality",
                        "weight",
                    ):
                        if key in raw:
                            rec[key] = raw[key]
                    self.records.append(rec)
                    self.source_ids.append(src_i)
                    if max_samples is not None and len(self.records) >= max_samples:
                        break
            if max_samples is not None and len(self.records) >= max_samples:
                break

        if not self.records:
            raise ValueError(f"No records loaded from manifests: {manifests}")

        self.weights = None
        if weights is not None:
            src_w = list(weights)
            if len(src_w) != len(manifests):
                raise ValueError("weights must match number of manifests")
            self.record_weights = [
                float(src_w[s]) * float(self.records[i].get("weight", 1.0))
                for i, s in enumerate(self.source_ids)
            ]
        else:
            self.record_weights = [float(r.get("weight", 1.0)) for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def _token_id(self, token: str) -> Optional[int]:
        ids = self.tokenizer.encode(token, add_special_tokens=False)
        return int(ids[0]) if ids else None

    def _has_marker(
        self,
        ids: List[int],
        start_tok: str,
        explicit_span: Any = None,
    ) -> bool:
        """True if text already contains the modality start marker (or explicit span)."""
        if explicit_span is not None and len(explicit_span) == 2:
            return True
        sid = self._token_id(start_tok)
        return sid is not None and sid in ids

    @staticmethod
    def _feat_token_count(feats) -> int:
        if feats.dim() == 2:
            return int(feats.shape[0])
        if feats.dim() == 3:
            return int(feats.shape[0] * feats.shape[1])
        return int(math.prod(feats.shape[:-1])) if feats.dim() > 1 else 1

    def _pad_id(self) -> int:
        pid = getattr(self.tokenizer, "pad_token_id", None)
        return int(pid) if pid is not None else 0

    def _assign_role_ids(self, ids: List[int]) -> List[int]:
        """Fill role_ids from chat special tokens (user/assistant/tool/...)."""
        roles = [0] * len(ids)
        id_to_role = {}
        for name, rid in ROLE_TO_ID.items():
            tid = self._token_id(f"<|{name}|>")
            if tid is not None:
                id_to_role[tid] = rid
        if not id_to_role:
            return roles
        current = 0
        for i, tok in enumerate(ids):
            if tok in id_to_role:
                current = id_to_role[tok]
            roles[i] = current
        return roles

    def _truncate(
        self,
        ids: List[int],
        labels: List[int],
        modality_ids: List[int],
    ) -> Tuple[List[int], List[int], List[int]]:
        if len(ids) <= self.block_size:
            return ids, labels, modality_ids
        return ids[: self.block_size], labels[: self.block_size], modality_ids[: self.block_size]

    def _expand_between_markers(
        self,
        ids: List[int],
        labels: List[int],
        modality_ids: List[int],
        start_token: str,
        end_token: str,
        n_slots: int,
        mod_id: int,
        *,
        blank_text_labels: bool = True,
        explicit_span: Optional[Sequence[int]] = None,
    ) -> Tuple[List[int], List[int], List[int], Optional[List[int]]]:
        """Ensure ``n_slots`` positions exist for modality features/codes.

        Prefer markers in text. If the gap is too short, insert pad tokens between
        start/end. Explicit ``[start, end)`` spans are honored when long enough;
        otherwise markers (or append-at-end) are used.
        """
        if n_slots <= 0:
            return ids, labels, modality_ids, None

        pad_id = self._pad_id()
        label_fill = -100 if blank_text_labels else None

        if explicit_span is not None and len(explicit_span) == 2:
            s, e = int(explicit_span[0]), int(explicit_span[1])
            s = max(0, min(s, len(ids)))
            e = max(s, min(e, len(ids)))
            if e - s >= n_slots:
                e = s + n_slots
                for i in range(s, e):
                    modality_ids[i] = mod_id
                    if blank_text_labels:
                        labels[i] = -100
                return ids, labels, modality_ids, [s, e]

        start_id = self._token_id(start_token)
        end_id = self._token_id(end_token)

        if start_id is not None and start_id in ids:
            s_mark = ids.index(start_id)
            if end_id is not None:
                try:
                    e_mark = ids.index(end_id, s_mark + 1)
                except ValueError:
                    e_mark = s_mark + 1
                    ids.insert(e_mark, end_id)
                    labels.insert(e_mark, -100)
                    modality_ids.insert(e_mark, 0)
            else:
                e_mark = s_mark + 1
                ids.insert(e_mark, pad_id)
                labels.insert(e_mark, -100)
                modality_ids.insert(e_mark, mod_id)

            content_s = s_mark + 1
            content_e = e_mark
            cur = content_e - content_s
            if cur < n_slots:
                need = n_slots - cur
                for i in range(need):
                    pos = content_s + cur + i
                    ids.insert(pos, pad_id)
                    labels.insert(pos, -100 if blank_text_labels else pad_id)
                    modality_ids.insert(pos, mod_id)
                content_e = content_s + n_slots
            else:
                content_e = content_s + n_slots
                for i in range(content_s, content_e):
                    modality_ids[i] = mod_id
                    if blank_text_labels:
                        labels[i] = -100
            content_e = min(content_e, len(ids))
            content_s = min(content_s, content_e)
            return ids, labels, modality_ids, [content_s, content_e]

        # No markers: append start + slots + end at the end of the sequence.
        insert_at = len(ids)
        chunk_ids: List[int] = []
        chunk_labels: List[int] = []
        chunk_mods: List[int] = []
        if start_id is not None:
            chunk_ids.append(start_id)
            chunk_labels.append(-100)
            chunk_mods.append(0)
        slot_s = insert_at + len(chunk_ids)
        for _ in range(n_slots):
            chunk_ids.append(pad_id)
            chunk_labels.append(-100 if blank_text_labels else (label_fill if label_fill is not None else pad_id))
            chunk_mods.append(mod_id)
        slot_e = slot_s + n_slots
        if end_id is not None:
            chunk_ids.append(end_id)
            chunk_labels.append(-100)
            chunk_mods.append(0)
        ids = ids + chunk_ids
        labels = labels + chunk_labels
        modality_ids = modality_ids + chunk_mods
        return ids, labels, modality_ids, [slot_s, slot_e]

    def _expand_all_marker_pairs(
        self,
        ids: List[int],
        labels: List[int],
        modality_ids: List[int],
        start_token: str,
        end_token: str,
        slot_counts: Sequence[int],
        mod_id: int,
        *,
        blank_text_labels: bool = True,
    ) -> Tuple[List[int], List[int], List[int], List[List[int]]]:
        """Expand **every** start/end marker pair (left→right) to the given slot counts."""
        spans: List[List[int]] = []
        start_id = self._token_id(start_token)
        if start_id is None or not slot_counts:
            return ids, labels, modality_ids, spans
        search_from = 0
        for n_slots in slot_counts:
            n_slots = int(n_slots)
            if n_slots <= 0:
                continue
            try:
                s_mark = ids.index(start_id, search_from)
            except ValueError:
                break
            # Temporarily restrict search by expanding only this occurrence via explicit
            # rewrite of the single-pair path starting at s_mark.
            end_id = self._token_id(end_token)
            pad_id = self._pad_id()
            if end_id is not None:
                try:
                    e_mark = ids.index(end_id, s_mark + 1)
                except ValueError:
                    e_mark = s_mark + 1
                    ids.insert(e_mark, end_id)
                    labels.insert(e_mark, -100)
                    modality_ids.insert(e_mark, 0)
            else:
                e_mark = s_mark + 1
                ids.insert(e_mark, pad_id)
                labels.insert(e_mark, -100)
                modality_ids.insert(e_mark, mod_id)
            content_s = s_mark + 1
            content_e = e_mark
            cur = content_e - content_s
            if cur < n_slots:
                need = n_slots - cur
                for i in range(need):
                    pos = content_s + cur + i
                    ids.insert(pos, pad_id)
                    labels.insert(pos, -100 if blank_text_labels else pad_id)
                    modality_ids.insert(pos, mod_id)
                content_e = content_s + n_slots
            else:
                content_e = content_s + n_slots
                for i in range(content_s, content_e):
                    modality_ids[i] = mod_id
                    if blank_text_labels:
                        labels[i] = -100
            content_e = min(content_e, len(ids))
            content_s = min(content_s, content_e)
            spans.append([content_s, content_e])
            # Continue after this pair's end marker (content_e may equal end index).
            search_from = content_e + 1
        return ids, labels, modality_ids, spans

    def _fill_all_marker_masks(
        self,
        ids: List[int],
        labels: List[int],
        modality_ids: List[int],
        start_token: str,
        end_token: str,
        slot_counts: Sequence[int],
        mod_id: int,
    ) -> Tuple[List[bool], List[int]]:
        """Build a bool mask covering all marker pairs; return (mask, kept_per_pair)."""
        mask = [False] * len(ids)
        kept: List[int] = []
        start_id = self._token_id(start_token)
        end_id = self._token_id(end_token)
        if start_id is None:
            return mask, kept
        search_from = 0
        for n_slots in slot_counts:
            n_slots = int(n_slots)
            try:
                s_mark = ids.index(start_id, search_from)
            except ValueError:
                kept.append(0)
                continue
            content_s = s_mark + 1
            if end_id is not None:
                try:
                    e_mark = ids.index(end_id, s_mark + 1)
                except ValueError:
                    e_mark = min(content_s + n_slots, len(ids))
            else:
                e_mark = min(content_s + n_slots, len(ids))
            content_e = min(content_s + n_slots, e_mark, len(ids))
            n_keep = 0
            for i in range(content_s, content_e):
                mask[i] = True
                modality_ids[i] = mod_id
                labels[i] = -100
                n_keep += 1
            kept.append(n_keep)
            search_from = e_mark + 1 if end_id is not None else content_e
        return mask, kept

    def _align_codes(self, seq_len: int, codes: Optional[List[int]], span: Optional[Sequence[int]]) -> Optional[List[int]]:
        if codes is None:
            return None
        labels = [-100] * seq_len
        if span is not None and len(span) == 2:
            s, e = int(span[0]), int(span[1])
            s = max(0, min(s, seq_len))
            e = max(s, min(e, seq_len))
            n = min(e - s, len(codes))
            for i in range(n):
                labels[s + i] = int(codes[i])
            return labels
        n = min(seq_len, len(codes))
        offset = seq_len - n
        for i in range(n):
            labels[offset + i] = int(codes[i])
        return labels

    def __getitem__(self, index: int) -> Dict[str, Any]:
        import torch

        rec = self.records[index]
        ids = self.tokenizer.encode(rec["text"], add_special_tokens=False)
        if self.stage in {"sft", "posttrain"}:
            labels = build_sft_labels(ids, self.tokenizer, rec.get("train_mask_roles"))
        else:
            labels = list(ids)

        modality_ids = [0] * len(ids)  # text by default; slots override below
        # Do not truncate yet — expand all modalities first, then truncate once.

        extras: Dict[str, Any] = {}
        understand_meta: List[Tuple[str, str, str, int, Any, Any, Any, Any]] = []

        # Prefer online raw media (trainable codec). Offline features are fallback.
        used_online_image = False
        used_online_audio = False

        image_paths = _resolve_path_list(self.data_root, rec, "image_path", "image_paths")
        if (
            self.prefer_online_media
            and image_paths
            and self._has_marker(ids, "<|image_start|>", rec.get("image_span"))
        ):
            n_markers = _count_marker_starts(ids, self._token_id("<|image_start|>"))
            paths = _align_paths_to_markers(
                image_paths, n_markers, kind="image_path(s)", sample_id=rec.get("id")
            )
            pixels_list = []
            slot_counts: List[int] = []
            for p in paths:
                pix = load_image_tensor(
                    p,
                    patch_size=self.image_patch_size,
                    max_side=self.max_image_side,
                    max_slots=self.max_image_slots,
                )
                pixels_list.append(pix)
                slot_counts.append(
                    _image_slot_count(pix.shape[-2], pix.shape[-1], self.image_patch_size)
                )
            ids, labels, modality_ids, _spans = self._expand_all_marker_pairs(
                ids,
                labels,
                modality_ids,
                "<|image_start|>",
                "<|image_end|>",
                slot_counts,
                MODALITY_TO_ID["image"],
                blank_text_labels=True,
            )
            extras["_image_pixels_list"] = pixels_list
            extras["_image_slot_counts"] = slot_counts
            extras["pixel_values"] = pixels_list[0]
            extras["_image_n_slots"] = sum(slot_counts)
            understand_meta.append(
                (
                    "image",
                    "<|image_start|>",
                    "<|image_end|>",
                    MODALITY_TO_ID["image"],
                    sum(slot_counts),
                    None,
                    None,
                    None,
                )
            )
            used_online_image = True

        audio_paths = _resolve_path_list(self.data_root, rec, "audio_path", "audio_paths")
        if (
            self.prefer_online_media
            and audio_paths
            and self._has_marker(ids, "<|audio_start|>", rec.get("audio_span"))
        ):
            n_markers = _count_marker_starts(ids, self._token_id("<|audio_start|>"))
            paths = _align_paths_to_markers(
                audio_paths, n_markers, kind="audio_path(s)", sample_id=rec.get("id")
            )
            frames_list = []
            slot_counts = []
            for p in paths:
                fr = load_audio_frames(
                    p, frame_dim=self.audio_frame_dim, max_frames=self.max_audio_frames
                )
                frames_list.append(fr)
                slot_counts.append(int(fr.shape[0]))
            ids, labels, modality_ids, _spans = self._expand_all_marker_pairs(
                ids,
                labels,
                modality_ids,
                "<|audio_start|>",
                "<|audio_end|>",
                slot_counts,
                MODALITY_TO_ID["audio"],
                blank_text_labels=True,
            )
            extras["_audio_frames_list"] = frames_list
            extras["_audio_slot_counts"] = slot_counts
            extras["audio_values"] = frames_list[0]
            extras["_audio_n_slots"] = sum(slot_counts)
            understand_meta.append(
                (
                    "audio",
                    "<|audio_start|>",
                    "<|audio_end|>",
                    MODALITY_TO_ID["audio"],
                    sum(slot_counts),
                    None,
                    None,
                    None,
                )
            )
            used_online_audio = True

        # Offline feature fallback (staged / debugging only).
        for kind, start_tok, end_tok, mod_id in (
            ("image", "<|image_start|>", "<|image_end|>", MODALITY_TO_ID["image"]),
            ("audio", "<|audio_start|>", "<|audio_end|>", MODALITY_TO_ID["audio"]),
            ("video", "<|video_start|>", "<|video_end|>", MODALITY_TO_ID["video"]),
        ):
            if kind == "image" and used_online_image:
                continue
            if kind == "audio" and used_online_audio:
                continue
            path = _as_path(self.data_root, rec.get(f"{kind}_feature"))
            if path is None or not path.exists():
                continue
            if not self._has_marker(ids, start_tok, rec.get(f"{kind}_span")):
                continue
            feats, grid_h, grid_w, frame_ids = _to_float_features(load_tensor_file(path))
            if feats.dim() == 1:
                feats = feats.unsqueeze(0)
            n_slots = self._feat_token_count(feats)
            ids, labels, modality_ids, _span = self._expand_between_markers(
                ids,
                labels,
                modality_ids,
                start_tok,
                end_tok,
                n_slots,
                mod_id,
                blank_text_labels=True,
                explicit_span=rec.get(f"{kind}_span"),
            )
            extras[f"{kind}_features"] = feats
            if kind == "video":
                if frame_ids is not None:
                    extras["video_frame_ids"] = torch.as_tensor(frame_ids).long().view(-1)
                elif feats.dim() == 3:
                    t, p = int(feats.shape[0]), int(feats.shape[1])
                    extras["video_frame_ids"] = (torch.arange(t * p) // max(p, 1)).long()
            if grid_h is not None:
                extras[f"{kind}_grid_h"] = torch.as_tensor(grid_h).long()
            if grid_w is not None:
                extras[f"{kind}_grid_w"] = torch.as_tensor(grid_w).long()
            understand_meta.append((kind, start_tok, end_tok, mod_id, feats, grid_h, grid_w, frame_ids))

        # Generation: continuous prefers target pixels; discrete codes remain as fallback.
        gen_markers = {
            "image": ("<|image_gen_start|>", "<|image_gen_end|>", MODALITY_TO_ID["image"]),
            "audio": ("<|audio_gen_start|>", "<|audio_gen_end|>", MODALITY_TO_ID["audio"]),
            "video": ("<|video_gen_start|>", "<|video_gen_end|>", MODALITY_TO_ID["video"]),
        }
        for kind in ("image", "audio", "video"):
            start_tok, end_tok, mod_id = gen_markers[kind]
            if kind == "image" and self.prefer_online_media:
                gen_paths = _resolve_path_list(
                    self.data_root, rec, "image_gen_path", "image_gen_paths"
                )
                if not gen_paths:
                    # Fallback: reuse understand path(s) when gen markers present.
                    gen_paths = _resolve_path_list(
                        self.data_root, rec, "image_path", "image_paths"
                    )
                if gen_paths and self._token_id(start_tok) in ids:
                    n_markers = _count_marker_starts(ids, self._token_id(start_tok))
                    paths = _align_paths_to_markers(
                        gen_paths,
                        n_markers,
                        kind="image_gen_path(s)",
                        sample_id=rec.get("id"),
                    )
                    pixels_list = []
                    slot_counts = []
                    for p in paths:
                        pix = load_image_tensor(
                            p,
                            patch_size=self.image_patch_size,
                            max_side=self.max_image_side,
                            max_slots=self.max_image_slots,
                        )
                        pixels_list.append(pix)
                        slot_counts.append(
                            _image_slot_count(
                                pix.shape[-2], pix.shape[-1], self.image_patch_size
                            )
                        )
                    ids, labels, modality_ids, _spans = self._expand_all_marker_pairs(
                        ids,
                        labels,
                        modality_ids,
                        start_tok,
                        end_tok,
                        slot_counts,
                        mod_id,
                        blank_text_labels=True,
                    )
                    extras["_gen_image_pixels_list"] = pixels_list
                    extras["_image_gen_slot_counts"] = slot_counts
                    extras["gen_pixel_values"] = pixels_list[0]
                    extras["_image_gen_n_slots"] = sum(slot_counts)
                    continue
            if kind == "audio" and self.prefer_online_media:
                gen_paths = _resolve_path_list(
                    self.data_root, rec, "audio_gen_path", "audio_gen_paths"
                )
                if not gen_paths:
                    gen_paths = _resolve_path_list(
                        self.data_root, rec, "audio_path", "audio_paths"
                    )
                if gen_paths and self._token_id(start_tok) in ids:
                    n_markers = _count_marker_starts(ids, self._token_id(start_tok))
                    paths = _align_paths_to_markers(
                        gen_paths,
                        n_markers,
                        kind="audio_gen_path(s)",
                        sample_id=rec.get("id"),
                    )
                    frames_list = []
                    slot_counts = []
                    for p in paths:
                        fr = load_audio_frames(
                            p,
                            frame_dim=self.audio_frame_dim,
                            max_frames=self.max_audio_frames,
                        )
                        frames_list.append(fr)
                        slot_counts.append(int(fr.shape[0]))
                    ids, labels, modality_ids, _spans = self._expand_all_marker_pairs(
                        ids,
                        labels,
                        modality_ids,
                        start_tok,
                        end_tok,
                        slot_counts,
                        mod_id,
                        blank_text_labels=True,
                    )
                    extras["_gen_audio_frames_list"] = frames_list
                    extras["_audio_gen_slot_counts"] = slot_counts
                    extras["gen_audio_values"] = frames_list[0]
                    extras["_audio_gen_n_slots"] = sum(slot_counts)
                    continue

            path = _as_path(self.data_root, rec.get(f"{kind}_codes"))
            inline = rec.get(f"{kind}_token_ids")
            codes = None
            if self.skip_discrete_codes:
                continue
            if path is not None and path.exists():
                codes = _to_long_codes(load_tensor_file(path)).tolist()
            elif inline is not None:
                codes = [int(x) for x in inline]
            if codes is None:
                continue
            ids, labels, modality_ids, span = self._expand_between_markers(
                ids,
                labels,
                modality_ids,
                start_tok,
                end_tok,
                len(codes),
                mod_id,
                blank_text_labels=True,
                explicit_span=rec.get(f"{kind}_gen_span"),
            )
            extras[f"{kind}_labels"] = self._align_codes(len(ids), codes, span)

        # Single truncate after all expansions.
        ids, labels, modality_ids = self._truncate(ids, labels, modality_ids)
        role_ids = self._assign_role_ids(ids)
        # Re-align gen labels after truncate.
        for kind in ("image", "audio", "video"):
            key = f"{kind}_labels"
            if key in extras and extras[key] is not None:
                lab = extras[key]
                if len(lab) > len(ids):
                    extras[key] = lab[: len(ids)]
                elif len(lab) < len(ids):
                    extras[key] = list(lab) + [-100] * (len(ids) - len(lab))

        # Rebuild understanding masks from final token sequence (all marker pairs).
        for kind, start_tok, end_tok, mod_id, feats_or_n, *_ in understand_meta:
            if kind == "image" and "_image_slot_counts" in extras:
                slot_counts = list(extras.pop("_image_slot_counts"))
                mask, kept = self._fill_all_marker_masks(
                    ids, labels, modality_ids, start_tok, end_tok, slot_counts, mod_id
                )
                pixels_list = extras.pop("_image_pixels_list", [])
                cropped = []
                for pix, n_full, n_keep in zip(pixels_list, slot_counts, kept):
                    if n_keep <= 0:
                        continue
                    if n_keep < n_full:
                        pix = _crop_pixels_to_n_slots(pix, n_keep, self.image_patch_size)
                    cropped.append(pix)
                if cropped:
                    extras["pixel_values"] = cropped[0]
                    if len(cropped) > 1:
                        extras["pixel_values_list"] = cropped
                else:
                    extras.pop("pixel_values", None)
                extras["image_token_mask"] = mask
                extras.pop("_image_n_slots", None)
                continue
            if kind == "audio" and "_audio_slot_counts" in extras:
                slot_counts = list(extras.pop("_audio_slot_counts"))
                mask, kept = self._fill_all_marker_masks(
                    ids, labels, modality_ids, start_tok, end_tok, slot_counts, mod_id
                )
                frames_list = extras.pop("_audio_frames_list", [])
                cropped = []
                for fr, n_full, n_keep in zip(frames_list, slot_counts, kept):
                    if n_keep <= 0:
                        continue
                    cropped.append(fr[:n_keep] if n_keep < n_full else fr)
                if cropped:
                    extras["audio_values"] = cropped[0]
                    if len(cropped) > 1:
                        extras["audio_values_list"] = cropped
                else:
                    extras.pop("audio_values", None)
                extras["audio_token_mask"] = mask
                extras.pop("_audio_n_slots", None)
                continue

            if isinstance(feats_or_n, int):
                n_slots = feats_or_n
            else:
                n_slots = self._feat_token_count(feats_or_n)
            mask, kept = self._fill_all_marker_masks(
                ids, labels, modality_ids, start_tok, end_tok, [n_slots], mod_id
            )
            n_keep = kept[0] if kept else 0
            feat_key = f"{kind}_features"
            if feat_key in extras and n_keep > 0 and n_keep < n_slots:
                feats = extras[feat_key]
                if feats.dim() == 2:
                    extras[feat_key] = feats[:n_keep]
                elif feats.dim() == 3:
                    flat = feats.reshape(-1, feats.shape[-1])[:n_keep]
                    extras[feat_key] = flat
                    if "video_frame_ids" in extras:
                        extras["video_frame_ids"] = extras["video_frame_ids"][:n_keep]
            extras[f"{kind}_token_mask"] = mask

        # Rebuild continuous generation masks (all pairs) + truncate-sync crop.
        if "_image_gen_slot_counts" in extras:
            slot_counts = list(extras.pop("_image_gen_slot_counts"))
            mask, kept = self._fill_all_marker_masks(
                ids,
                labels,
                modality_ids,
                "<|image_gen_start|>",
                "<|image_gen_end|>",
                slot_counts,
                MODALITY_TO_ID["image"],
            )
            pixels_list = extras.pop("_gen_image_pixels_list", [])
            cropped = []
            for pix, n_full, n_keep in zip(pixels_list, slot_counts, kept):
                if n_keep <= 0:
                    continue
                if n_keep < n_full:
                    pix = _crop_pixels_to_n_slots(pix, n_keep, self.image_patch_size)
                cropped.append(pix)
            if cropped:
                extras["gen_pixel_values"] = cropped[0]
                if len(cropped) > 1:
                    extras["gen_pixel_values_list"] = cropped
                extras["image_gen_token_mask"] = mask
            else:
                extras.pop("gen_pixel_values", None)
            extras.pop("_image_gen_n_slots", None)
        elif "_image_gen_n_slots" in extras:
            extras.pop("_image_gen_n_slots", None)

        if "_audio_gen_slot_counts" in extras:
            slot_counts = list(extras.pop("_audio_gen_slot_counts"))
            mask, kept = self._fill_all_marker_masks(
                ids,
                labels,
                modality_ids,
                "<|audio_gen_start|>",
                "<|audio_gen_end|>",
                slot_counts,
                MODALITY_TO_ID["audio"],
            )
            frames_list = extras.pop("_gen_audio_frames_list", [])
            cropped = []
            for fr, n_full, n_keep in zip(frames_list, slot_counts, kept):
                if n_keep <= 0:
                    continue
                cropped.append(fr[:n_keep] if n_keep < n_full else fr)
            if cropped:
                extras["gen_audio_values"] = cropped[0]
                if len(cropped) > 1:
                    extras["gen_audio_values_list"] = cropped
                extras["audio_gen_token_mask"] = mask
            else:
                extras.pop("gen_audio_values", None)
            extras.pop("_audio_gen_n_slots", None)
        else:
            extras.pop("_audio_gen_n_slots", None)

        extras.pop("_image_n_slots", None)
        extras.pop("_audio_n_slots", None)
        # Drop internal lists if empty leftovers.
        for k in list(extras.keys()):
            if k.startswith("_"):
                extras.pop(k, None)

        item: Dict[str, Any] = {
            "input_ids": ids,
            "labels": labels,
            "modality_ids": modality_ids,
            "role_ids": role_ids,
            "attention_mask": [1] * len(ids),
        }
        item.update(extras)
        return item


def multimodal_collate_fn(
    features: List[Dict[str, Any]],
    pad_token_id: int = 0,
) -> Dict[str, Any]:
    """Pad text fields and stack optional multimodal tensors."""
    import torch

    max_len = max(len(f["input_ids"]) for f in features)
    batch: Dict[str, Any] = {
        "input_ids": [],
        "attention_mask": [],
        "labels": [],
        "modality_ids": [],
        "role_ids": [],
    }
    for key in ("image_labels", "audio_labels", "video_labels"):
        if any(key in f for f in features):
            batch[key] = []

    for f in features:
        L = len(f["input_ids"])
        pad = max_len - L
        batch["input_ids"].append(list(f["input_ids"]) + [pad_token_id] * pad)
        batch["attention_mask"].append(list(f.get("attention_mask", [1] * L)) + [0] * pad)
        batch["labels"].append(list(f["labels"]) + [-100] * pad)
        batch["modality_ids"].append(list(f.get("modality_ids", [0] * L)) + [0] * pad)
        batch["role_ids"].append(list(f.get("role_ids", [0] * L)) + [0] * pad)
        for key in ("image_labels", "audio_labels", "video_labels"):
            if key not in batch:
                continue
            vals = f.get(key)
            if vals is None:
                batch[key].append([-100] * max_len)
            else:
                batch[key].append(list(vals) + [-100] * (max_len - len(vals)))

    out = {k: torch.tensor(v) for k, v in batch.items()}

    def _pad_token_masks(kind: str) -> None:
        """Pad modality token masks even when only online media (no features) is present."""
        key_m = f"{kind}_token_mask"
        online_key = {"image": "pixel_values", "audio": "audio_values"}.get(kind)
        has_mask = any(key_m in f for f in features)
        has_online = online_key is not None and any(online_key in f for f in features)
        has_feat = any(f"{kind}_features" in f for f in features)
        if not (has_mask or has_online or has_feat):
            return
        masks = []
        for f in features:
            mask = list(f.get(key_m, [False] * len(f["input_ids"])))
            mask = mask + [False] * (max_len - len(mask))
            masks.append(mask)
        out[key_m] = torch.tensor(masks, dtype=torch.bool)

    def _pad_mask_and_feat(kind: str, feat_dim_default: int = 768):
        key_f = f"{kind}_features"
        key_m = f"{kind}_token_mask"
        # Always keep token masks for online codec path (pixel_values / audio_values).
        _pad_token_masks(kind)
        if not any(key_f in f for f in features):
            return
        feats = []
        max_n = 1
        for f in features:
            if key_f in f:
                t = f[key_f]
                if t.dim() == 3:
                    # video [T,P,D] -> flatten tokens
                    t = t.reshape(-1, t.shape[-1])
                max_n = max(max_n, t.shape[0])
        dim = None
        for f in features:
            if key_f in f:
                t = f[key_f]
                if t.dim() == 3:
                    t = t.reshape(-1, t.shape[-1])
                dim = t.shape[-1]
                break
        dim = dim or feat_dim_default
        for f in features:
            if key_f in f:
                t = f[key_f]
                if t.dim() == 3:
                    t = t.reshape(-1, t.shape[-1])
                if t.shape[0] < max_n:
                    pad = t.new_zeros((max_n - t.shape[0], t.shape[-1]))
                    t = torch.cat([t, pad], dim=0)
                elif t.shape[0] > max_n:
                    t = t[:max_n]
                feats.append(t)
            else:
                feats.append(torch.zeros(max_n, dim))
        out[key_f] = torch.stack(feats, dim=0)
        # Optional frame ids for video
        if kind == "video" and any("video_frame_ids" in f for f in features):
            frame_ids = []
            for f in features:
                if "video_frame_ids" in f:
                    fi = f["video_frame_ids"].view(-1)
                    if fi.numel() < max_n:
                        fi = torch.cat([fi, fi.new_zeros(max_n - fi.numel())], dim=0)
                    frame_ids.append(fi[:max_n])
                else:
                    frame_ids.append(torch.zeros(max_n, dtype=torch.long))
            out["video_frame_ids"] = torch.stack(frame_ids, dim=0)
        # Optional image grids (aligned to feature token count)
        if kind == "image":
            for gkey in ("image_grid_h", "image_grid_w"):
                if not any(gkey in f for f in features):
                    continue
                grids = []
                for f in features:
                    if gkey in f:
                        g = torch.as_tensor(f[gkey]).long().view(-1)
                        if g.numel() < max_n:
                            g = torch.cat([g, g.new_zeros(max_n - g.numel())], dim=0)
                        grids.append(g[:max_n])
                    else:
                        grids.append(torch.zeros(max_n, dtype=torch.long))
                out[gkey] = torch.stack(grids, dim=0)

    _pad_mask_and_feat("image")
    _pad_mask_and_feat("audio")
    _pad_mask_and_feat("video")

    # Online end-to-end media tensors (variable H×W: pad to batch max, keep real hw).
    # Multi-image: pixel_values_list -> [B, M, 3, H, W] + pixel_hw [B, M, 2].
    def _collate_image_key(single_key: str, list_key: str, out_pixels: str, out_hw: str) -> None:
        has_list = any(list_key in f for f in features)
        has_single = any(single_key in f for f in features)
        if not (has_list or has_single):
            return
        per_sample: List[List[Any]] = []
        for f in features:
            if list_key in f:
                per_sample.append(list(f[list_key]))
            elif single_key in f:
                per_sample.append([f[single_key]])
            else:
                per_sample.append([])
        max_m = max((len(x) for x in per_sample), default=0)
        if max_m <= 0:
            return
        if max_m == 1 and not has_list:
            # Keep legacy [B,3,H,W] layout.
            flat = [{single_key: ps[0]} if ps else {} for ps in per_sample]
            # Reuse _stack_images on synthetic features
            synth = []
            for f, ps in zip(features, per_sample):
                d = {k: v for k, v in f.items() if k != single_key and k != list_key}
                if ps:
                    d[single_key] = ps[0]
                synth.append(d)
            out[out_pixels], out[out_hw] = _stack_images(synth, single_key)
            return
        # Multi-image batch: [B, M, 3, H, W]
        max_h = max_w = 1
        for ps in per_sample:
            for p in ps:
                max_h = max(max_h, int(p.shape[-2]))
                max_w = max(max_w, int(p.shape[-1]))
        import torch

        stacked_b = []
        hw_b = []
        for ps in per_sample:
            imgs = []
            hws = []
            for m in range(max_m):
                if m < len(ps):
                    p = ps[m]
                    h, w = int(p.shape[-2]), int(p.shape[-1])
                    if h < max_h or w < max_w:
                        p = torch.nn.functional.pad(
                            p, (0, max_w - w, 0, max_h - h), mode="constant", value=0.0
                        )
                    imgs.append(p)
                    hws.append([h, w])
                else:
                    imgs.append(torch.zeros(3, max_h, max_w))
                    hws.append([0, 0])
            stacked_b.append(torch.stack(imgs, dim=0))
            hw_b.append(hws)
        out[out_pixels] = torch.stack(stacked_b, dim=0)
        out[out_hw] = torch.tensor(hw_b, dtype=torch.long)

    _collate_image_key("pixel_values", "pixel_values_list", "pixel_values", "pixel_hw")
    _collate_image_key("gen_pixel_values", "gen_pixel_values_list", "gen_pixel_values", "gen_pixel_hw")
    if any("image_gen_token_mask" in f for f in features):
        masks = []
        for f in features:
            mask = list(f.get("image_gen_token_mask", [False] * len(f["input_ids"])))
            mask = mask + [False] * (max_len - len(mask))
            masks.append(mask)
        out["image_gen_token_mask"] = torch.tensor(masks, dtype=torch.bool)
    if any("audio_values" in f for f in features):
        frames = []
        lengths = []
        max_t = 1
        dim = None
        for f in features:
            if "audio_values" in f:
                t = f["audio_values"]
                max_t = max(max_t, int(t.shape[0]))
                dim = int(t.shape[-1])
        dim = dim or 80
        for f in features:
            if "audio_values" in f:
                t = f["audio_values"]
                lengths.append(int(t.shape[0]))
                if t.shape[0] < max_t:
                    pad = t.new_zeros((max_t - t.shape[0], t.shape[-1]))
                    t = torch.cat([t, pad], dim=0)
                frames.append(t[:max_t])
            else:
                lengths.append(0)
                frames.append(torch.zeros(max_t, dim))
        out["audio_values"] = torch.stack(frames, dim=0)
        out["audio_lengths"] = torch.tensor(lengths, dtype=torch.long)
    if any("gen_audio_values" in f for f in features):
        frames = []
        lengths = []
        max_t = 1
        dim = None
        for f in features:
            if "gen_audio_values" in f:
                t = f["gen_audio_values"]
                max_t = max(max_t, int(t.shape[0]))
                dim = int(t.shape[-1])
        dim = dim or 80
        for f in features:
            if "gen_audio_values" in f:
                t = f["gen_audio_values"]
                lengths.append(int(t.shape[0]))
                if t.shape[0] < max_t:
                    pad = t.new_zeros((max_t - t.shape[0], t.shape[-1]))
                    t = torch.cat([t, pad], dim=0)
                frames.append(t[:max_t])
            else:
                lengths.append(0)
                frames.append(torch.zeros(max_t, dim))
        out["gen_audio_values"] = torch.stack(frames, dim=0)
        out["gen_audio_lengths"] = torch.tensor(lengths, dtype=torch.long)
    if any("audio_gen_token_mask" in f for f in features):
        masks = []
        for f in features:
            mask = list(f.get("audio_gen_token_mask", [False] * len(f["input_ids"])))
            mask = mask + [False] * (max_len - len(mask))
            masks.append(mask)
        out["audio_gen_token_mask"] = torch.tensor(masks, dtype=torch.bool)
    return out


def _stack_images(features: List[Dict[str, Any]], key: str):
    """Pad variable-resolution [3,H,W] images to batch max; return (pixels, hw)."""
    import torch

    items: List[Optional[Any]] = []
    hws: List[Tuple[int, int]] = []
    max_h = max_w = 1
    for f in features:
        if key in f:
            p = f[key]
            h, w = int(p.shape[-2]), int(p.shape[-1])
            items.append(p)
            hws.append((h, w))
            max_h = max(max_h, h)
            max_w = max(max_w, w)
        else:
            items.append(None)
            hws.append((0, 0))
    stacked = []
    for p, (h, w) in zip(items, hws):
        if p is None or h == 0 or w == 0:
            stacked.append(torch.zeros(3, max_h, max_w))
            continue
        if h < max_h or w < max_w:
            p = torch.nn.functional.pad(p, (0, max_w - w, 0, max_h - h), mode="constant", value=0.0)
        stacked.append(p)
    return torch.stack(stacked, dim=0), torch.tensor(hws, dtype=torch.long)


def load_image_tensor(
    path: Path,
    patch_size: int = 8,
    max_side: int = 0,
    max_slots: int = 10000,
):
    """Load RGB as float [-1,1] at **native** resolution, shape [3,H,W].

    - Uses the image's real H×W (only pad up so H,W divisible by ``patch_size``).
    - ``max_slots``: if patch grid would exceed budget, center-crop (no downsample).
    - ``max_side``: optional extra side cap; 0 disables.
    - Larger ``patch_size`` => fewer slots for the same pixels.
    """
    import torch

    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    if path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict):
            obj = obj.get("pixels") or obj.get("image") or obj.get("data")
        t = torch.as_tensor(obj).float()
        if t.dim() == 3 and t.shape[0] not in (1, 3) and t.shape[-1] in (1, 3):
            t = t.permute(2, 0, 1)
        if t.min() >= 0 and t.max() <= 1.5:
            t = t * 2.0 - 1.0
        return _native_image_tensor(
            t, patch_size=patch_size, max_side=max_side, max_slots=max_slots
        )

    try:
        from PIL import Image
        import numpy as np
    except ImportError as exc:
        raise ImportError("Pillow and numpy required for online image loading") from exc

    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype="float32") / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous() * 2.0 - 1.0
    return _native_image_tensor(
        t, patch_size=patch_size, max_side=max_side, max_slots=max_slots
    )


def _native_image_tensor(
    t,
    patch_size: int = 8,
    max_side: int = 0,
    max_slots: int = 10000,
):
    """Optional side/slot crop, then pad H/W to multiples of patch_size."""
    import torch

    _, h, w = t.shape
    if max_side > 0 and (h > max_side or w > max_side):
        th = min(h, max_side)
        tw = min(w, max_side)
        top = max(0, (h - th) // 2)
        left = max(0, (w - tw) // 2)
        t = t[:, top : top + th, left : left + tw]
        _, h, w = t.shape

    if max_slots > 0:
        t = _crop_to_max_slots(t, patch_size=patch_size, max_slots=max_slots)
        _, h, w = t.shape

    ph = patch_size
    th = ((h + ph - 1) // ph) * ph
    tw = ((w + ph - 1) // ph) * ph
    if th != h or tw != w:
        t = torch.nn.functional.pad(
            t.unsqueeze(0), (0, tw - w, 0, th - h), mode="replicate"
        ).squeeze(0)
    return t.contiguous()


def _crop_to_max_slots(t, patch_size: int, max_slots: int):
    """Center-crop to the largest patch-aligned window with slots <= max_slots."""
    _, h, w = t.shape
    ph = patch_size
    gh = max(1, h // ph)
    gw = max(1, w // ph)
    if gh * gw <= max_slots:
        # May still have remainder pixels; caller pads. Use full content height/width.
        return t

    aspect = w / max(h, 1)
    best_gh, best_gw = 1, 1
    for cand_gh in range(1, gh + 1):
        max_gw = max_slots // cand_gh
        if max_gw < 1:
            break
        asp_gw = max(1, int(round(cand_gh * aspect)))
        cand_gw = min(gw, max_gw, asp_gw)
        if cand_gh * cand_gw > best_gh * best_gw:
            best_gh, best_gw = cand_gh, cand_gw
        # Also try filling width budget when aspect wants more width.
        cand_gw2 = min(gw, max_gw)
        if cand_gh * cand_gw2 <= max_slots and cand_gh * cand_gw2 > best_gh * best_gw:
            # Prefer closer aspect.
            if abs(cand_gw2 / cand_gh - aspect) <= abs(best_gw / best_gh - aspect) + 1e-6:
                best_gh, best_gw = cand_gh, cand_gw2

    th = min(h, best_gh * ph)
    tw = min(w, best_gw * ph)
    th = max(ph, (th // ph) * ph)
    tw = max(ph, (tw // ph) * ph)
    top = max(0, (h - th) // 2)
    left = max(0, (w - tw) // 2)
    return t[:, top : top + th, left : left + tw]


def _image_slot_count(height: int, width: int, patch_size: int) -> int:
    """Slots = ceil(H/p) * ceil(W/p); for aligned canvas equals (H/p)*(W/p)."""
    gh = max(1, (height + patch_size - 1) // patch_size)
    gw = max(1, (width + patch_size - 1) // patch_size)
    return gh * gw


def _crop_pixels_to_n_slots(pixels, n_slots: int, patch_size: int):
    """Crop [3,H,W] to a patch-aligned top rectangle covering at least n_slots.

    Used after block_size truncation so codec does not encode dropped slots.
    """
    import torch

    if n_slots <= 0:
        return pixels
    _, h, w = pixels.shape
    ph = max(int(patch_size), 1)
    gw = max(1, w // ph)
    full = _image_slot_count(h, w, ph)
    if n_slots >= full:
        return pixels
    rows = max(1, (n_slots + gw - 1) // gw)
    h_keep = min(h, rows * ph)
    return pixels[:, :h_keep, :].contiguous()


def _count_marker_starts(ids: List[int], start_id: Optional[int]) -> int:
    if start_id is None:
        return 0
    return sum(1 for t in ids if t == start_id)


def _resolve_path_list(root: Path, rec: Dict[str, Any], singular: str, plural: str) -> List[Path]:
    """Support ``image_path`` or ``image_paths`` (list/str)."""
    raw = rec.get(plural)
    if raw is None:
        one = rec.get(singular)
        raw = [one] if one else []
    elif isinstance(raw, (str, Path)):
        raw = [raw]
    out: List[Path] = []
    for p in raw:
        path = _as_path(root, str(p) if p is not None else None)
        if path is not None and path.exists():
            out.append(path)
    return out


def _align_paths_to_markers(
    paths: List[Path],
    n_markers: int,
    *,
    kind: str,
    sample_id: Any = None,
) -> List[Path]:
    """Align media paths to marker count; raise on ambiguous mismatch."""
    if n_markers <= 0:
        return []
    if len(paths) == n_markers:
        return list(paths)
    if len(paths) == 1 and n_markers > 1:
        # Explicit single-path reuse across repeated markers.
        return list(paths) * n_markers
    if len(paths) > n_markers:
        return list(paths[:n_markers])
    raise ValueError(
        f"{kind}: marker count ({n_markers}) != path count ({len(paths)}) "
        f"for sample id={sample_id!r}. Provide matching *_paths or a single path to reuse."
    )


def load_audio_frames(path: Path, frame_dim: int = 80, max_frames: int = 256):
    """Load audio frame features [T, D] from .pt/.npy (mel / SSL frames)."""
    obj = load_tensor_file(path)
    import torch

    if isinstance(obj, dict):
        frames = obj.get("frames")
        if frames is None:
            frames = obj.get("features")
        if frames is None:
            frames = obj.get("data")
        t = torch.as_tensor(frames).float()
    else:
        t = torch.as_tensor(obj).float()
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if t.shape[-1] != frame_dim and t.shape[0] == frame_dim:
        t = t.transpose(0, 1)
    if max_frames > 0 and t.shape[0] > max_frames:
        t = t[:max_frames]
    return t


def write_feature_tensor(path: PathLike, tensor, **meta) -> None:
    """Helper to dump a feature/code file in the recommended format."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if meta:
        payload = {"features" if "codes" not in meta else "codes": tensor, **meta}
        # If caller passed codes= explicitly, prefer that key.
        if "codes" in meta:
            payload = {"codes": meta["codes"], **{k: v for k, v in meta.items() if k != "codes"}}
            if not torch.is_tensor(payload["codes"]):
                payload["codes"] = torch.as_tensor(payload["codes"])
        torch.save(payload, path)
    else:
        torch.save(torch.as_tensor(tensor), path)


def iter_manifest_rows(path: PathLike) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)
