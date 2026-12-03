"""按用户和接口作用域缓存编码；同一在途请求只执行一次。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Protocol
from urllib.parse import urlsplit

from .assets import MAX_ASSET_BYTES, valid_digest, valid_owner
from .domain import model_id

ENCODING_TEXT_LIMIT = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class VibeCacheKey:
    owner: str
    image_digest: str
    model: str
    information_extracted: float
    endpoint_scope: str
    encoding_version: str = "1"

    def __post_init__(self):
        valid_owner(self.owner)
        valid_digest(self.image_digest)
        valid_digest(self.endpoint_scope)
        if not isinstance(self.model, str) or self.model != model_id(self.model):
            raise ValueError("编码缓存必须使用精确型号")
        value = self.information_extracted
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1 or not math.isfinite(value):
            raise ValueError("信息提取量应在 0-1 之间")
        object.__setattr__(self, "information_extracted", float(value))
        if not isinstance(self.encoding_version, str) or not self.encoding_version or len(self.encoding_version) > 80:
            raise ValueError("编码版本无效")

    @property
    def fingerprint(self) -> str:
        text = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()


def make_vibe_cache_key(owner: str, data: bytes, model: str, information_extracted: float, *,
                        protocol: str, base_url: str, provider_id: str, encoding_version: str = "1") -> VibeCacheKey:
    if not isinstance(data, bytes) or not data or len(data) > MAX_ASSET_BYTES:
        raise ValueError("待编码图片应为 1 字节至 24 MB")
    if not isinstance(protocol, str) or protocol not in {"novelai", "native"}:
        raise ValueError("当前协议不支持编码缓存")
    if not isinstance(base_url, str) or not isinstance(provider_id, str) or not provider_id or len(provider_id) > 80:
        raise ValueError("编码接口作用域无效")
    try:
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("编码接口地址无效")
        _ = url.port
    except ValueError as exc:
        raise ValueError("编码接口地址无效") from exc
    scope = json.dumps([protocol, base_url.rstrip("/"), provider_id], ensure_ascii=False)
    return VibeCacheKey(owner, hashlib.sha256(data).hexdigest(), model_id(model), information_extracted,
                        hashlib.sha256(scope.encode()).hexdigest(), encoding_version)


class VibeCacheStore(Protocol):
    def get_encoding(self, key: VibeCacheKey) -> str | None: ...

    def put_encoding(self, key: VibeCacheKey, encoding: str) -> None: ...


def _cache_warning(error: Exception):
    logging.getLogger(__name__).warning("编码缓存不可用，使用当前请求结果：%s", type(error).__name__)


class VibeEncodingCache:
    def __init__(self, store: VibeCacheStore, *, on_error: Callable[[Exception], None] = _cache_warning):
        self.store = store
        self.on_error = on_error
        self._pending: dict[VibeCacheKey, asyncio.Task] = {}
        self._closed = False

    async def _cached(self, key):
        try:
            result = await asyncio.to_thread(self.store.get_encoding, key)
            if result is not None and (not isinstance(result, str) or not result.strip()):
                raise ValueError("缓存编码无效")
            return result
        except Exception as exc:
            self.on_error(exc)
            return None

    async def _encode(self, key, encode):
        cached = await self._cached(key)
        if cached is not None:
            return cached
        result = await encode()
        if not isinstance(result, str) or not result.strip():
            raise ValueError("图片编码结果为空")
        if len(result.encode("utf-8")) <= ENCODING_TEXT_LIMIT:
            try:
                await asyncio.to_thread(self.store.put_encoding, key, result)
            except Exception as exc:
                self.on_error(exc)
        return result

    def _finished(self, key, task):
        if self._pending.get(key) is task:
            self._pending.pop(key)
        if not task.cancelled():
            task.exception()

    async def get_or_encode(self, key: VibeCacheKey, encode: Callable[[], Awaitable[str]]) -> str:
        if not isinstance(key, VibeCacheKey):
            raise ValueError("编码缓存键无效")
        if self._closed:
            raise RuntimeError("编码缓存已关闭")
        cached = await self._cached(key)
        if self._closed:
            raise RuntimeError("编码缓存已关闭")
        if cached is not None:
            return cached
        task = self._pending.get(key)
        if task is None:
            task = asyncio.create_task(self._encode(key, encode))
            self._pending[key] = task
            task.add_done_callback(lambda finished: self._finished(key, finished))
        # 单个等待者取消不会取消其它等待者共用的请求。
        return await asyncio.shield(task)

    async def close(self):
        self._closed = True
        tasks = list(self._pending.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
