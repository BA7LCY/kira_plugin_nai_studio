"""图片来源套用接口仅准备参数，不保存草稿或生成图片。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .assets import AssetMissing
from .invocation import CallerIdentity
from .picture_application import PictureApplicationService, picture_application_record
from .recipes import parse_recipe_inputs


class PictureApply(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    source_kind: str
    source: str = Field(min_length=1, max_length=120)
    base: dict
    mode: str = "all"
    selected_fields: list[str] = Field(default_factory=list)
    explicit: dict = Field(default_factory=dict)
    current_inputs: dict = Field(default_factory=dict)


class PictureAPI:
    def __init__(self, service: PictureApplicationService, caller: Callable[[], CallerIdentity]):
        self.service = service
        self._caller = caller

    async def apply(self, payload: PictureApply) -> dict:
        try:
            caller = self._caller()
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
        if payload.source_kind not in ("gallery", "asset"):
            raise HTTPException(422, "网页图片来源需为图库或已保存素材")
        try:
            current = parse_recipe_inputs(payload.current_inputs)
            value = await asyncio.to_thread(
                self.service.apply, caller, payload.source_kind, payload.source, payload.base,
                mode=payload.mode, selected_fields=payload.selected_fields,
                explicit=payload.explicit, current_inputs=current,
            )
        except AssetMissing as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            if self._caller() != caller:
                raise ValueError("图片套用调用者已变化，请重新操作")
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
        return picture_application_record(value)
