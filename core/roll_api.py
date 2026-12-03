"""认证重画准备接口共用来源服务，不提交绘图或修改用户历史。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .assets import AssetMissing
from .invocation import CallerIdentity
from .recipes import RecipeMissing
from .roll_service import RollService, roll_record


class RollPrepare(BaseModel):
    model_config = {"strict": True, "extra": "forbid"}
    source_kind: str
    source: str
    count: int = Field(default=1, ge=1, le=8)
    seed: int = Field(default=0, ge=0, le=4294967295)


class RollAPI:
    def __init__(self, service: RollService, caller: Callable[[], CallerIdentity], *,
                 batch_limit: Callable[[], int]):
        self.service = service
        self._caller = caller
        self.batch_limit = batch_limit

    def actor(self):
        try:
            value = self._caller()
            if not isinstance(value, CallerIdentity):
                raise ValueError("重画调用者来源无效")
            return value
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc

    async def prepare(self, payload: RollPrepare) -> dict:
        caller = self.actor()
        try:
            value = await asyncio.to_thread(
                self.service.prepare, caller, payload.source_kind, payload.source,
                count=payload.count, max_count=self.batch_limit(), seed=payload.seed,
            )
        except (AssetMissing, RecipeMissing) as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if self.actor() != caller:
            raise HTTPException(503, "重画调用者已变化，请重新操作")
        return {"状态": "重画参数已准备，尚未生成", **roll_record(value)}
