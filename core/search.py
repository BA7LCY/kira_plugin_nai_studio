"""Find stored pictures by what was asked for, never by status labels."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from heapq import heappush, heapreplace, nlargest
from itertools import islice

KINDS = ("character", "clothing", "scene", "action", "item", "unclassified")
HANDLE_PREFIX = "nai-"

# A saved style name is a deliberate label, so a hit there outranks the same
# word appearing somewhere in a long prompt. Fragment names sit in between.
PRESET_WEIGHT = 100
FRAGMENT_WEIGHT = 20
PROMPT_WEIGHT = 1


def fold(value):
    """Case and spacing must not decide whether a tag matches."""
    return " ".join(str(value or "").split()).casefold()


def split_terms(query):
    # Tags are comma separated; one line without commas is a single phrase.
    # The full-width comma is what a Chinese keyboard produces.
    seen = []
    for part in str(query or "").replace("，", ",").split(","):
        term = fold(part)
        if term and term not in seen:
            seen.append(term)
    return seen


def _letter(char):
    """Only plain Latin letters count as a tag's flesh, not digits or CJK."""
    return char.isascii() and char.isalpha()


def matches(text, term):
    """Count tag-boundary matches of one term inside a folded field.

    Tags touch punctuation and digit prefixes, so ``girl`` still matches
    ``1girl`` and ``cat`` matches ``cat_ears``. A neighbouring Latin letter
    means the term is merely a slice of a longer word: ``cat`` never matches
    ``catalog``. Chinese has no spaces, so Chinese terms stay substring based.
    """
    if not term:
        return 0
    if not term.isascii():
        return text.count(term)
    total = 0
    start = 0
    while True:
        found = text.find(term, start)
        if found < 0:
            return total
        end = found + len(term)
        before = text[found - 1] if found else ""
        after = text[end] if end < len(text) else ""
        if not _letter(before) and not _letter(after):
            total += 1
        start = found + 1


def haystack(job):
    """Everything a person could have said to ask for this picture."""
    preset, fragments, prompt = fields(job)
    return fold(" ".join(part for part in (preset, fragments, prompt) if part))


def fields(job):
    """The three searchable fields, kept apart because they score differently."""
    request = job.get("request") or {}
    preset = fold(job.get("preset", ""))
    fragments = []
    for item in job.get("fragments") or []:
        if isinstance(item, dict):
            fragments += [item.get("name", ""), item.get("prompt", "")]
    prompt = fold(" ".join(str(request.get(key, "")) for key in ("prompt", "negative_prompt")))
    return preset, fold(" ".join(str(part) for part in fragments)), prompt


def score(job, terms):
    """Weighted hit count; every term still has to appear somewhere."""
    if not terms:
        return 0
    preset, fragments, prompt = fields(job)
    total = 0
    for term in terms:
        preset_hits = matches(preset, term)
        fragment_hits = matches(fragments, term)
        prompt_hits = matches(prompt, term)
        if not (preset_hits or fragment_hits or prompt_hits):
            return 0
        total += (
            preset_hits * PRESET_WEIGHT
            + fragment_hits * FRAGMENT_WEIGHT
            + prompt_hits * PROMPT_WEIGHT
        )
    return total


def kinds(job):
    """Categories of the presets and fragments this picture was drawn with."""
    found = set()
    category = job.get("category")
    if category:
        found.add(str(category))
    for item in job.get("fragments") or []:
        if isinstance(item, dict) and item.get("category"):
            found.add(str(item["category"]))
    return found


def window(date="", days_ago=None, now=None):
    """Calendar bounds in local time; the model never does date maths."""
    moment = now or datetime.now()
    if date:
        try:
            day = datetime.strptime(str(date).strip(), "%Y-%m-%d")
        except ValueError:
            raise ValueError("日期要写成 2026-11-05 这样") from None
    elif days_ago is not None:
        if isinstance(days_ago, bool) or not isinstance(days_ago, int):
            raise ValueError("days_ago 需为整数天数")
        if not 0 <= days_ago <= 3650:
            raise ValueError("days_ago 要在 0 到 3650 之间")
        day = moment - timedelta(days=days_ago)
    else:
        return None
    start = day.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.timestamp(), (start + timedelta(days=1)).timestamp()


def describe_age(created, now=None):
    if not created:
        return "时间未知"
    moment = now or datetime.now()
    days = (moment.date() - datetime.fromtimestamp(created).date()).days
    if days <= 0:
        return "今天"
    if days == 1:
        return "昨天"
    if days == 2:
        return "前天"
    return f"{days} 天前"


def handle(job_id):
    return HANDLE_PREFIX + str(job_id)


def normalized_handle(value):
    """完整编号可带 nai- 前缀，忽略大小写和首尾空格。"""
    wanted = str(value or "").strip().casefold()
    return wanted.removeprefix(HANDLE_PREFIX)


def resolve(jobs, value):
    wanted = normalized_handle(value)
    return next((job for job in jobs if str(job.get("id", "")).casefold() == wanted), None) if wanted else None


@dataclass(frozen=True, slots=True)
class PictureSearch:
    terms: tuple[str, ...]
    kind: str
    bounds: tuple[float, float] | None
    limit: int

    @classmethod
    def parse(cls, query="", kind="", date="", days_ago=None, limit=8, now=None):
        if kind and kind not in KINDS:
            raise ValueError("分类编号无效：" + str(kind))
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise ValueError("limit 要在 1 到 20 之间")
        return cls(tuple(split_terms(query)), kind, window(date, days_ago, now), limit)

    def rank(self, jobs, *, available=None, newest_first=False):
        """保留精确评分和同分顺序，只持有前 limit 页结果。"""
        def rows():
            for job in jobs:
                created = float(job.get("created") or 0)
                if self.bounds and not self.bounds[0] <= created < self.bounds[1]:
                    continue
                if self.kind and self.kind not in kinds(job):
                    continue
                hit = score(job, self.terms)
                if self.terms and not hit:
                    continue
                yield hit, created, job

        if newest_first and not self.terms:
            available_rows = (row for row in rows() if available is None or available(row[2]["id"]))
            return [job for _, _, job in islice(available_rows, self.limit)]
        if available is None:
            return [job for _, _, job in nlargest(self.limit, rows(), key=lambda row: (row[0], row[1]))]

        best = []
        for order, (hit, created, job) in enumerate(rows()):
            key = (hit, created, -order)
            if len(best) == self.limit and key <= best[0][0]:
                continue
            # 排名进不了当前前几名时不用查磁盘；缺图永不占名额。
            if not available(job["id"]):
                continue
            entry = (key, job)
            if len(best) < self.limit:
                heappush(best, entry)
            else:
                heapreplace(best, entry)
        return [job for _, job in sorted(best, reverse=True)]


def rank(jobs, query="", kind="", date="", days_ago=None, limit=8, now=None):
    return PictureSearch.parse(query, kind, date, days_ago, limit, now).rank(jobs)


def excerpt(job, limit=70):
    text = " ".join(str((job.get("request") or {}).get("prompt", "")).replace("|", " ").split())
    return text if len(text) <= limit else text[:limit] + "…"
