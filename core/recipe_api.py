"""方案管理接口只适配请求、归属和错误，不提交绘图任务。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .assets import AssetInUse, AssetMissing, CreationConflict
from .invocation import CallerIdentity
from .recipe_service import RecipeService, application_record
from .recipes import RecipeMissing, parse_recipe_inputs, recipe_record


class RecipeWrite(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    name: str
    request: dict
    inputs: dict = Field(default_factory=dict)
    seed_policy: str = "random"
    description: str = ""
    favorite: bool = False
    tags: list[str] = Field(default_factory=list)
    revision: int = Field(default=0, ge=0)


class RecipeApply(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    base: dict | None = None
    mode: str = "all"
    selected_fields: list[str] = Field(default_factory=list)
    explicit: dict = Field(default_factory=dict)
    current_inputs: dict = Field(default_factory=dict)
    inputs: dict | None = None
    apply_inputs: bool | None = None


class RecipeAPI:
    def __init__(self, service: RecipeService, caller: Callable[[], CallerIdentity], *, default_request: Callable):
        self.service = service
        self._caller = caller
        self.default_request = default_request

    def actor(self):
        try:
            return self._caller()
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc

    @staticmethod
    async def invoke(function, *args, **kwargs):
        try:
            return await asyncio.to_thread(function, *args, **kwargs)
        except (RecipeMissing, AssetMissing) as exc:
            raise HTTPException(404, str(exc)) from exc
        except (CreationConflict, AssetInUse) as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    def check(self, caller):
        if self.actor() != caller:
            raise HTTPException(503, "方案调用者已变化，请重新操作")

    async def template(self):
        caller = self.actor()
        value = await self.invoke(self.default_request, caller, "")
        self.check(caller)
        result = asdict(value)
        result.pop("reference", None)
        result["prompt"] = ""
        return {"request": result, "inputs": {"image": "", "vibe": "", "director": []}, "seed_policy": "random"}

    async def page(self, query="", offset=0, limit=40):
        caller = self.actor()
        result = await self.invoke(self.service.page, caller, query=query, offset=offset, limit=limit)
        self.check(caller)
        return result

    async def get(self, identity):
        caller = self.actor()
        value = await self.invoke(self.service.get, caller, identity)
        self.check(caller)
        return recipe_record(value)

    async def save(self, payload: RecipeWrite, identity=None):
        caller = self.actor()
        try:
            inputs = parse_recipe_inputs(payload.inputs)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        value = await self.invoke(
            self.service.save, caller, payload.name, payload.request, identity=identity,
            expected_revision=payload.revision, inputs=inputs, seed_policy=payload.seed_policy,
            description=payload.description, favorite=payload.favorite, tags=tuple(payload.tags),
        )
        self.check(caller)
        return recipe_record(value)

    async def delete(self, identity, revision):
        caller = self.actor()
        removed = await self.invoke(self.service.delete, caller, identity, expected_revision=revision)
        self.check(caller)
        return {"deleted": removed}

    async def apply(self, identity, payload: RecipeApply):
        caller = self.actor()
        try:
            current = parse_recipe_inputs(payload.current_inputs)
            inputs = parse_recipe_inputs(payload.inputs) if payload.inputs is not None else None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        base = payload.base
        if base is None:
            base = await self.invoke(self.default_request, caller, identity)
            self.check(caller)
        value = await self.invoke(
            self.service.apply, caller, identity, base, mode=payload.mode, selected_fields=payload.selected_fields,
            explicit=payload.explicit, current_inputs=current, inputs=inputs, apply_inputs=payload.apply_inputs,
        )
        self.check(caller)
        return application_record(value)
