"""轻量 Danbooru 查词；只把一个规范化候选词发给官方只读接口。"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

import aiohttp

TAG_URL = "https://danbooru.donmai.us/tags.json"
TAG_MAX_LENGTH = 80
TAG_MODES = ("exact", "fuzzy")
TAG_PATTERN = rf"[a-zA-Z0-9_()!+.'~:\-]{{1,{TAG_MAX_LENGTH}}}"
MAX_RESULTS = 5
MAX_BODY = 96 * 1024
_TAG = re.compile(TAG_PATTERN)
_CATEGORIES = {0: "通用", 1: "画师", 3: "作品", 4: "角色", 5: "资料"}
_THROTTLED = "Danbooru 暂时限制了查询频率，稍后再试"


@dataclass(frozen=True, slots=True)
class TagRow:
    name: str
    category: int
    count: int
    deprecated: bool

    def facts(self):
        return {
            "标签": self.name, "类别": _CATEGORIES.get(self.category, "其他"),
            "帖子数": self.count, "已废弃": self.deprecated,
        }


@dataclass(frozen=True, slots=True)
class TagResult:
    state: str
    rows: tuple[TagRow, ...] = ()
    reason: str = ""
    exact: bool = False

    def facts(self):
        state = {
            "found": "找到了", "deprecated": "标签已废弃", "empty": "没找到",
            "failed": "没查成", "disabled": "查标签已关闭",
        }[self.state]
        result = {"状态": state}
        if self.rows:
            result["匹配"] = "精确" if self.exact else "近似"
            result["标签"] = [row.facts() for row in self.rows]
        if self.reason:
            result["说明"] = self.reason
        return result


class _LookupError(Exception):
    pass


def normalize_tag(value):
    if not isinstance(value, str) or len(value) > TAG_MAX_LENGTH or not _TAG.fullmatch(value):
        raise ValueError("只查一个英文标签或词根；多词用下划线，不填整句、列表、网址或通配符，例如 orange_cat")
    if not any(char.isalnum() for char in value):
        raise ValueError("标签至少要有一个英文字母或数字")
    return value.lower()


def _parse(payload, tag, exact):
    if not isinstance(payload, list) or len(payload) > (2 if exact else 20):
        raise _LookupError("Danbooru 回的内容不像标签列表")
    rows = {}
    for item in payload:
        if not isinstance(item, dict):
            raise _LookupError("Danbooru 回的标签资料不完整")
        name, category = item.get("name"), item.get("category")
        count, deprecated = item.get("post_count"), item.get("is_deprecated")
        if (
            not isinstance(name, str) or type(category) is not int
            or type(count) is not int or count < 0 or type(deprecated) is not bool
        ):
            raise _LookupError("Danbooru 回的标签资料不完整")
        if (name != tag if exact else tag not in name):
            raise _LookupError("Danbooru 回的标签与查询不符")
        if _TAG.fullmatch(name):
            rows.setdefault(name, TagRow(name, category, count, deprecated))
    matches = tuple(sorted(rows.values(), key=lambda row: (
        row.name != tag, row.deprecated, not row.name.startswith(tag), -row.count, row.name,
    ))[:MAX_RESULTS])
    if not matches:
        return TagResult("empty")
    return TagResult(
        "deprecated" if all(row.deprecated for row in matches) else "found", matches,
        exact=matches[0].name == tag,
    )


def _retry_delay(value):
    """尊重服务器给的等待秒数或 HTTP 日期；缺省至少退避一秒。"""
    if value:
        value = value.strip()
        try:
            delay = (float(value) if value.isascii() and value.isdecimal()
                     else parsedate_to_datetime(value).timestamp() - time.time())
            if math.isfinite(delay):
                return max(1.0, delay)
        except (TypeError, ValueError, OverflowError, OSError):
            pass
    return 1.0


class _RequestRate:
    """任意一秒最多十次；突发额度十次，随后每秒恢复一次。"""

    def __init__(self, *, burst=10, interval=1.0):
        self._burst, self._interval = burst, interval
        self._starts = deque()
        self._credit_clock = 0.0
        self.blocked_until = 0.0

    def ready_at(self, now):
        while self._starts and self._starts[0] + 1.0 <= now:
            self._starts.popleft()
        window = self._starts[0] + 1.0 if len(self._starts) >= 10 else now
        credit = self._credit_clock - (self._burst - 1) * self._interval
        return max(now, window, credit)

    def start(self, now):
        self._starts.append(now)
        self._credit_clock = max(now, self._credit_clock) + self._interval

    def defer(self, now, delay):
        self.blocked_until = max(self.blocked_until, now + delay)


@dataclass(slots=True)
class _SendTicket:
    deadline: float
    sent: bool = False


class TagLookup:
    """全插件共享节流与缓存；合并同词请求，保留独立调用的取消。"""

    def __init__(self, *, enabled, fetch=None, clock=time.monotonic, timeout=3.0, interval=1.0, burst=10):
        self._enabled = enabled
        self._fetch = fetch
        self._clock, self._timeout = clock, timeout
        self._cache = OrderedDict()
        self._pending = {}
        self._rate = _RequestRate(burst=burst, interval=interval)
        self._session = None
        self._closed = False

    def _available(self):
        return not self._closed and self._enabled()

    async def lookup(self, value, *, mode="exact"):
        if not self._available():
            return TagResult("disabled")
        tag = normalize_tag(value)
        if mode not in TAG_MODES:
            raise ValueError("查法只支持 exact（精确）或 fuzzy（找近似拼写）")
        deadline = self._clock() + self._timeout
        try:
            result = self._cached((tag, True))
            # 模糊查的成功结果也要缓存一整天；已知的新精确记录仍优先。
            if mode == "fuzzy" and (result is None or result.state == "empty"):
                alternate = self._cached((tag, False))
                if alternate is not None:
                    return alternate
            if result is None:
                result = await self._step(tag, True, deadline)
            if mode == "fuzzy" and result.state == "empty":
                result = await self._step(tag, False, deadline)
        except asyncio.TimeoutError:
            result = TagResult("failed", reason="等 Danbooru 的时间到了，不能判断标签是否存在")
        return result if self._available() else TagResult("disabled")

    def _cached(self, key):
        cached = self._cache.get(key)
        if cached is not None:
            if cached[0] > self._clock():
                self._cache.move_to_end(key)
                return cached[1]
            self._cache.pop(key)
        return None

    async def _step(self, tag, exact, deadline):
        if not self._available():
            return TagResult("disabled")
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise asyncio.TimeoutError
        key = (tag, exact)
        cached = self._cached(key)
        if cached is not None:
            return cached
        task = self._pending.get(key)
        if task is None:
            if len(self._pending) >= 10:
                return TagResult("failed", reason="等着查词的人太多了，稍后再试")
            task = self._pending[key] = asyncio.create_task(self._run(key, deadline))
        return await asyncio.wait_for(asyncio.shield(task), remaining)

    async def _run(self, key, deadline):
        try:
            result = await asyncio.wait_for(self._request(*key, deadline), deadline - self._clock())
            if self._available() and result.state in {"found", "deprecated", "empty"}:
                ttl = 900.0 if result.state == "empty" else 86400.0
                self._cache[key] = (self._clock() + ttl, result)
                self._cache.move_to_end(key)
                if len(self._cache) > 256:
                    self._cache.popitem(last=False)
            return result
        except asyncio.TimeoutError:
            return TagResult("failed", reason="等 Danbooru 的时间到了，不能判断标签是否存在")
        except _LookupError as exc:
            return TagResult("failed", reason=str(exc))
        except (aiohttp.ClientError, OSError, ValueError):
            return TagResult("failed", reason="连不上 Danbooru 或读不到结果，不能判断标签是否存在")
        finally:
            self._pending.pop(key, None)

    async def _wait_for_slot(self, deadline, *, claim):
        while True:
            if not self._available():
                raise _LookupError("查标签已关闭，这次没有发送请求")
            now = self._clock()
            if now >= deadline:
                raise asyncio.TimeoutError
            if now < self._rate.blocked_until:
                raise _LookupError(_THROTTLED)
            start = self._rate.ready_at(now)
            if start >= deadline:
                raise asyncio.TimeoutError
            if start <= now:
                # 读闸门和占用名额之间没有 await，同一事件循环里不会超发。
                if claim:
                    self._rate.start(now)
                return
            await asyncio.sleep(start - now)

    async def _request(self, tag, exact, deadline):
        custom = self._fetch
        # 已知限流或关闭时不建连接。官方传输在写请求头前再检查并占位。
        await self._wait_for_slot(deadline, claim=custom is not None)
        params = {"search[name]": tag, "limit": "2"} if exact else {
            "search[name_matches]": f"*{tag}*", "search[order]": "count", "limit": "20",
        }
        payload = await custom(params) if custom is not None else await self._fetch_official(params, deadline)
        return _parse(payload, tag, exact)

    async def _before_headers(self, _session, context, _params):
        # aiohttp 在真正写入头部前触发公开钩子，内部重试沿用同一个票据。
        ticket = context.trace_request_ctx
        if ticket.sent:
            raise _LookupError("Danbooru 连接中断，未重发本次请求，不能判断标签是否存在")
        await self._wait_for_slot(ticket.deadline, claim=True)
        ticket.sent = True

    async def _fetch_official(self, params, deadline):
        if self._session is None:
            trace = aiohttp.TraceConfig()
            trace.on_request_headers_sent.append(self._before_headers)
            self._session = aiohttp.ClientSession(
                cookie_jar=aiohttp.DummyCookieJar(), trust_env=False, trace_configs=[trace],
                headers={"User-Agent": "Kira-NovelAI-Studio", "Accept": "application/json"},
            )
        async with self._session.get(
            TAG_URL, params=params, allow_redirects=False, trace_request_ctx=_SendTicket(deadline),
        ) as response:
            if response.status == 429:
                self._rate.defer(self._clock(), _retry_delay(response.headers.get("Retry-After")))
                raise _LookupError(_THROTTLED)
            if response.status != 200 or response.content_type != "application/json":
                raise _LookupError("Danbooru 暂时没有返回可用的标签资料")
            body = bytearray()
            async for chunk in response.content.iter_chunked(8192):
                if len(body) + len(chunk) > MAX_BODY:
                    raise _LookupError("Danbooru 回的标签资料太大，已停止读取")
                body.extend(chunk)
            return json.loads(body)

    async def close(self):
        self._closed = True
        tasks = tuple(self._pending.values())
        for task in tasks:
            task.cancel()
        try:
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self._pending.clear()
            self._cache.clear()
            if self._session is not None:
                await self._session.close()
                self._session = None
