"""认证比较接口仅返回只读参数，归属由当前调用来源决定。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .assets import AssetMissing
from .gallery_comparison import GalleryComparisonService
from .invocation import CallerIdentity


class GalleryCompare(BaseModel):
    model_config = {"strict": True, "extra": "forbid"}
    ids: list[str] = Field(min_length=2, max_length=4)


class GalleryComparisonAPI:
    def __init__(self, service: GalleryComparisonService, caller: Callable[[], CallerIdentity]):
        self.service = service
        self._caller = caller

    def actor(self):
        try:
            caller = self._caller()
            if not isinstance(caller, CallerIdentity):
                raise ValueError("比较调用者来源无效")
            return caller
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc

    async def compare(self, payload: GalleryCompare) -> dict:
        caller = self.actor()
        try:
            result = await asyncio.to_thread(self.service.compare, caller, payload.ids)
        except AssetMissing as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if self.actor() != caller:
            raise HTTPException(503, "比较调用者已变化，请重新操作")
        return result
