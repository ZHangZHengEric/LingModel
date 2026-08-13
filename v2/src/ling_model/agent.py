"""Minimal agent action helpers: structured JSON actions <-> token ids.

Keeps grammar simple and generalizable: one action object per turn, optional
coordinate bins, no heavy schema engine in v0.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple


ACTION_TYPES = (
    "final_response",
    "tool_call",
    "click",
    "type",
    "key",
    "scroll",
    "drag",
    "wait",
    "file",
    "memory_read",
    "memory_write",
    "image_generate",
    "image_edit",
)

ACTION_TO_ID = {name: i for i, name in enumerate(ACTION_TYPES)}
ID_TO_ACTION = {i: name for name, i in ACTION_TO_ID.items()}


def encode_action(action: Dict[str, Any], coordinate_bins: int = 1024) -> Dict[str, Any]:
    """Encode a structured action into head targets."""
    name = action.get("action", "final_response")
    action_id = ACTION_TO_ID.get(name, ACTION_TO_ID["final_response"])
    coords = None
    target = action.get("target") or {}
    if "x" in target and "y" in target:
        x = int(max(0, min(coordinate_bins - 1, round(float(target["x"]) * (coordinate_bins - 1)))))
        y = int(max(0, min(coordinate_bins - 1, round(float(target["y"]) * (coordinate_bins - 1)))))
        coords = (x, y)
    return {
        "action_id": action_id,
        "coordinates": coords,
        "state_id": int(action.get("state_id", 0)),
        "payload": action,
    }


def decode_action(
    action_id: int,
    coordinates: Optional[Tuple[int, int]] = None,
    state_id: int = 0,
    coordinate_bins: int = 1024,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    name = ID_TO_ACTION.get(int(action_id), "final_response")
    out: Dict[str, Any] = {"action": name, "state_id": int(state_id)}
    if coordinates is not None:
        x, y = coordinates
        out["target"] = {
            "x": float(x) / max(coordinate_bins - 1, 1),
            "y": float(y) / max(coordinate_bins - 1, 1),
        }
    if payload:
        out.update({k: v for k, v in payload.items() if k not in out})
    return out


def render_action_text(action: Dict[str, Any]) -> str:
    return f"<|tool_call|>{json.dumps(action, ensure_ascii=False)}<|end_tool_call|>"


def parse_action_text(text: str) -> Optional[Dict[str, Any]]:
    match = re.search(r"<\|tool_call\|>(.*?)<\|end_tool_call\|>", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def build_agent_turn(
    user: str,
    assistant_text: str = "",
    actions: Optional[List[Dict[str, Any]]] = None,
    observation: Optional[str] = None,
) -> str:
    parts = [f"<|user|>{user}<|end_turn|>"]
    body = assistant_text
    for action in actions or []:
        body += render_action_text(action)
    if body:
        parts.append(f"<|assistant|>{body}<|end_turn|>")
    if observation is not None:
        parts.append(f"<|observation|>{observation}<|end_turn|>")
    return "".join(parts)
