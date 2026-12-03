"""图库筛选规则；日期沿既有本地日历边界，关键词沿标签匹配。"""

import re
from dataclasses import dataclass, field

from .search import fields, fold, haystack, matches, split_terms, window


def search_text(item: dict, job: dict) -> str:
    """拼出参与关键词判定的文字；图库索引与即时过滤共用同一份规则。"""
    searchable = {"preset": job.get("preset") if isinstance(job.get("preset"), str) else "",
                  "fragments": job.get("fragments") if isinstance(job.get("fragments"), list) else [],
                  "request": {}}
    preset, fragments, _ = fields(searchable)
    values = [preset, fragments]
    values.extend(str(item.get(key) or "") for key in ("prompt", "negative_prompt", "model"))
    return fold(" ".join(values))


def index_text(item: dict, job: dict, *, display: str | None = None) -> str:
    """索引正文：判定文字之外再并入请求原文，保证候选一定是命中集合的超集。

    图片自带的元数据会覆盖请求里的提示词，判定文字因此不再包含请求原文；
    索引仍把请求原文留着，最多多扫几行再由 accepts 剔除，绝不会漏掉结果。
    """
    # 聊天按原请求评分；原提示词与负面提示词之间的短语也必须能进入候选。
    request = job.get("request")
    raw = haystack(job if isinstance(request, dict) else {**job, "request": {}})
    if display is None:
        display = search_text(item, job)
    return display if raw in display else fold(display + " " + raw)


@dataclass(frozen=True, slots=True)
class GalleryQuery:
    query: str = ""
    date_from: str = ""
    date_to: str = ""
    batch: str = ""
    terms: tuple[str, ...] = field(init=False)
    start: float | None = field(init=False)
    end: float | None = field(init=False)

    def __post_init__(self):
        for name, maximum in (("query", 512), ("date_from", 10), ("date_to", 10), ("batch", 80)):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value.strip()) > maximum:
                raise ValueError(f"图库筛选{name}须为不超过{maximum}字的文本")
            object.__setattr__(self, name, value.strip())
        terms = tuple(split_terms(self.query))
        if len(terms) > 16:
            raise ValueError("图库关键词最多16项，用逗号分开")
        object.__setattr__(self, "terms", terms)
        start = self._date(self.date_from, "开始日期")
        end = self._date(self.date_to, "结束日期")
        object.__setattr__(self, "start", start[0] if start else None)
        object.__setattr__(self, "end", end[1] if end else None)
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("开始日期不能晚于结束日期")

    @staticmethod
    def _date(value: str, label: str):
        if not value:
            return None
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError(f"{label}要写成2026-11-05这样")
        try:
            return window(date=value)
        except (ValueError, OverflowError, OSError):
            raise ValueError(f"{label}不是有效的本地日期") from None

    @property
    def active(self) -> bool:
        return bool(self.terms or self.date_from or self.date_to or self.batch)

    def sql(self) -> tuple[list[str], list]:
        clauses, parameters = [], []
        if self.start is not None:
            clauses.append("created>=?")
            parameters.append(self.start)
        if self.end is not None:
            clauses.append("created<?")
            parameters.append(self.end)
        if self.batch:
            clauses.append("json_extract(data, '$.batch')=?")
            parameters.append(self.batch)
        return clauses, parameters

    def accepts(self, item: dict, job: dict) -> bool:
        if not self.terms:
            return True
        return self.accepts_text(search_text(item, job))

    def accepts_text(self, text: str) -> bool:
        return all(matches(text, term) for term in self.terms)
