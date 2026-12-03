"""业务所需的小接口；不导入框架，不提供万能服务容器。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Protocol

from .fragment_service import PreparedFragments
from .vibe_cache import VibeCacheKey


class SessionDirectory(Protocol):
    """兼容层只读取或明确创建聊天，返回值由适配器解释。"""

    async def get_session(self, sid: str, *, ensure_session: bool = False) -> object | None: ...


class JobQueue(Protocol):
    """同步接收入队；校验和持久化完成之后才返回任务标识。"""

    def submit(self, jobs: list[dict], *, fragment_plan: PreparedFragments | None = None) -> list[str]: ...


class EncodingCache(Protocol):
    """同一作用域内共用有效编码；失败结果不复用。"""

    async def get_or_encode(self, key: VibeCacheKey, encode: Callable[[], Awaitable[str]]) -> str: ...
