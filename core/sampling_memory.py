"""按用户、会话和基础模型记住六项采样设置。

只存数值和采样器名字，不存提示词、种子或身份信息；同一用户的不同会话、
不同基础模型各记一份，互不串用。
"""

from __future__ import annotations

SAMPLING_FIELDS = ("steps", "scale", "cfg_rescale", "sampler", "noise_schedule", "variety_plus")
# 一份状态里最多留这么多条记录；超了先丢最早用过的那条。
LIMIT = 64


def _saved(state) -> dict:
    values = state.get("sampling") if isinstance(state, dict) else None
    return dict(values) if isinstance(values, dict) else {}


def key(sid: str, model: str) -> str:
    """一个会话在一个基础模型上一条记录。"""
    return f"{sid}\n{model}"


def remember(state, sid: str, model: str, request) -> dict:
    """返回带本次六项设置的新映射；同样的会话和模型只留最新一条。"""
    entry = {field: getattr(request, field) for field in SAMPLING_FIELDS}
    saved = _saved(state)
    saved.pop(key(sid, model), None)
    saved[key(sid, model)] = entry
    while len(saved) > LIMIT:
        saved.pop(next(iter(saved)))
    return saved


def recall(state, sid: str, model: str) -> dict:
    """这个会话在这个模型上记过的六项；没记过就是空。"""
    entry = _saved(state).get(key(sid, model))
    if not isinstance(entry, dict):
        return {}
    return {field: entry[field] for field in SAMPLING_FIELDS if field in entry}


def plain(value) -> str:
    """3.0 说成 3，4.5 说成 4.5。"""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def describe(values) -> str:
    """把六项说成人话。"""
    pieces = []
    if "steps" in values:
        pieces.append(f"{values['steps']} 步")
    if "scale" in values:
        pieces.append(f"CFG {plain(values['scale'])}")
    if "cfg_rescale" in values:
        pieces.append(f"重缩放 {plain(values['cfg_rescale'])}")
    if values.get("sampler"):
        pieces.append(f"采样 {values['sampler']}")
    if values.get("noise_schedule"):
        pieces.append(f"噪声 {values['noise_schedule']}")
    pieces.append("加变化" if values.get("variety_plus") else "不加变化")
    return "，".join(pieces)
