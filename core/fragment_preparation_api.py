"""认证文字片段准备入口；每次主动准备只读，不生成或推进顺序。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .fragment_image_application import FragmentImageBatch, FragmentImageSource
from .fragment_preparation import (
    FragmentPreparation,
    FragmentPreparationService,
    preparation_record,
)
from .fragment_service import PreparedFragments
from .invocation import CallerIdentity


class FragmentPrepare(BaseModel):
    model_config = {"strict": True, "extra": "forbid"}
    prompt: str = Field(min_length=1, max_length=12000)
    model: str = ""
    fragments: list[str] = Field(default_factory=list, max_length=16)
    preset: str = "none"
    count: int = Field(default=1, ge=1, le=8)
    seed: int = Field(default=0, ge=0, le=4294967295)
    size: str | None = None
    steps: int | None = None
    scale: float | None = None


class FragmentPreparationAPI:
    def __init__(self, service: Callable[[], FragmentPreparationService], caller: Callable[[], CallerIdentity], *,
                 options: Callable, batch_limit: Callable[[], int], allowed: Callable[[CallerIdentity, str], None]):
        self.service = service
        self._caller = caller
        self.options = options
        self.batch_limit = batch_limit
        self.allowed = allowed

    def actor(self):
        try:
            caller = self._caller()
            if not isinstance(caller, CallerIdentity):
                raise ValueError("片段准备缺少真实调用者")
            return caller
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc

    async def prepare(self, payload: FragmentPrepare) -> dict:
        caller = self.actor()
        model = None
        async def confirm():
            if self.actor() != caller:
                raise HTTPException(503, "片段准备调用者已变化，请重新操作")
            if model is not None:
                self.allowed(caller, model)
        async def finish(pictures):
            return FragmentImageBatch(pictures, FragmentImageSource(), "", (), tuple("" for _ in pictures))
        def remember(plan: PreparedFragments):
            if plan.caller != caller:
                raise ValueError("片段准备归属不一致")
        try:
            maximum = self.batch_limit()
            if type(maximum) is not int or not 1 <= maximum <= 8 or payload.count > maximum:
                raise ValueError("准备张数超过当前批量上限")
            options = await asyncio.to_thread(self.options, caller, payload)
            model = options["model"]
            await confirm()
            result = await self.service().prepare(
                caller, options["model"], payload.fragments, count=payload.count, options=options,
                remember=remember, confirm=confirm, finish=finish,
            )
            if (not isinstance(result, FragmentPreparation) or result.plan.caller != caller
                    or len(result.batch.pictures) != payload.count):
                raise ValueError("片段准备结果与调用者或张数不一致")
            await confirm()
            return {"状态": "片段参数已准备，尚未生成", **preparation_record(result)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
