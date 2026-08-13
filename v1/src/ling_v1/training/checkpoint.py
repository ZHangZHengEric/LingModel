"""Atomic rank-zero checkpoints with optimizer, scheduler, scaler, and RNG state."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def save_checkpoint(
    directory: str | Path,
    *,
    model,
    optimizer,
    scheduler,
    scaler,
    step: int,
    epoch: int,
    extra_state: dict[str, Any] | None = None,
) -> None:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "step": step,
        "epoch": epoch,
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "extra_state": extra_state or {},
    }
    temporary = path / "training_state.pt.tmp"
    final = path / "training_state.pt"
    torch.save(payload, temporary)
    os.replace(temporary, final)


def load_checkpoint(path: str | Path, *, model, optimizer, scheduler, scaler) -> tuple[int, int, dict[str, Any]]:
    source = Path(path)
    if source.is_dir():
        source = source / "training_state.pt"
    payload: dict[str, Any] = torch.load(source, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    unwrap_model(model).load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload["scaler"] is not None:
        scaler.load_state_dict(payload["scaler"])
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"])
    if torch.cuda.is_available() and payload["rng"]["cuda"] is not None:
        torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
    return int(payload["step"]), int(payload["epoch"]), dict(payload.get("extra_state", {}))
