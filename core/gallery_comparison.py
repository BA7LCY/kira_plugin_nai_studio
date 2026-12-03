"""图库比较只列出真实已知参数，不补默认值或评判画面质量。"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence

from .invocation import CallerIdentity

COMPARE_FIELDS = ("prompt", "negative_prompt", "model", "width", "height", "seed", "sampler", "steps", "scale")
_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")


def comparison_ids(values: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or not 2 <= len(values) <= 4:
        raise ValueError("请选择2–4张图片比较")
    if any(not isinstance(item, str) or _ID.fullmatch(item) is None for item in values):
        raise ValueError("比较图片编号无效")
    if len(set(values)) != len(values):
        raise ValueError("比较图片不能重复")
    return tuple(values)


def known_comparison_fields(value: Mapping) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError("比较参数无效")
    result = {}
    for key in COMPARE_FIELDS:
        item = value.get(key)
        if key in {"prompt", "negative_prompt", "model", "sampler"}:
            maximum = 16000 if key in {"prompt", "negative_prompt"} else 256
            if isinstance(item, str) and len(item) <= maximum:
                try:
                    item.encode("utf-8")
                except UnicodeError:
                    continue
                result[key] = item
        elif key == "scale":
            if type(item) in (int, float) and 0 <= item <= 100 and math.isfinite(item):
                result[key] = item
        else:
            maximum = 4294967295 if key == "seed" else 16384 if key in {"width", "height"} else 1000
            minimum = 0 if key == "seed" else 1
            if type(item) is int and minimum <= item <= maximum:
                result[key] = item
    return result


class GalleryComparisonService:
    def __init__(self, read_item: Callable[[CallerIdentity, str], Mapping]):
        self.read_item = read_item

    def compare(self, caller: CallerIdentity, ids: Sequence[str]) -> dict:
        if not isinstance(caller, CallerIdentity):
            raise ValueError("比较调用者来源无效")
        ids = comparison_ids(ids)
        items = []
        for identity in ids:
            item = self.read_item(caller, identity)
            if not isinstance(item, Mapping) or item.get("id") != identity:
                raise ValueError("比较图片来源编号不一致")
            items.append({"id": identity, "fields": known_comparison_fields(item.get("fields"))})
        rows = []
        for field in COMPARE_FIELDS:
            values = [item["fields"].get(field) for item in items]
            rows.append({"field": field, "values": values, "different": any(value != values[0] for value in values[1:])})
        return {"items": items, "rows": rows}
