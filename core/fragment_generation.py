"""动态文字片段的稳定意图与逐图组装，不读取游标、聊天或网络。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping

from .domain import family, join_prompts
from .fragment_service import PreparedFragments
from .generation_application import ComposedGeneration


def fragment_intent(parameters: Mapping) -> str:
    if not isinstance(parameters, Mapping):
        raise ValueError("片段生成意图无效")
    try:
        text = json.dumps(dict(parameters), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        data = text.encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("片段生成参数无法冻结") from exc
    if len(data) > 256 * 1024:
        raise ValueError("片段生成参数过长")
    return "fragment-intent:" + hashlib.sha256(data).hexdigest()


def compose_fragment_batch(plan: PreparedFragments, compose: Callable, options: Mapping) -> tuple[ComposedGeneration, ...]:
    if not isinstance(plan, PreparedFragments) or not callable(compose) or not isinstance(options, Mapping):
        raise ValueError("缺少有效片段计划或组装服务")
    if "fragment_prompt" in options or options.get("model") != plan.model:
        raise ValueError("片段计划与组装模型不一致")
    result = []
    for picture in plan.expansion.pictures:
        item = compose(fragment_prompt=join_prompts(*(pick.expanded for pick in picture)), **dict(options))
        if (not isinstance(item, ComposedGeneration) or family(item.request.model) != plan.model
                or item.request.reference or item.request.vibe or item.request.director):
            raise ValueError("动态文字片段组装结果无效")
        result.append(item)
    return tuple(result)
