"""管理接口只转换请求和错误，素材规则由应用服务执行。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from fastapi import HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .asset_service import AssetService
from .assets import MAX_ASSET_BYTES, AssetInUse, AssetMissing, CreationConflict, asset_record
from .invocation import CallerIdentity


class AssetUpdate(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    revision: int = Field(ge=0)
    name: str | None = None
    description: str | None = None
    favorite: bool | None = None
    tags: list[str] | None = None
    mode: str | None = None


class AssetFromGallery(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    task_id: str
    name: str
    mode: str = "image"


class AssetAPI:
    def __init__(self, service: AssetService, caller: Callable[[], CallerIdentity],
                 read_gallery: Callable[[CallerIdentity, str], bytes], *, thumbnail_image: Callable[[bytes], bytes]):
        self.service = service
        self._caller = caller
        self.read_gallery = read_gallery
        self.thumbnail_image = thumbnail_image

    def actor(self):
        try:
            return self._caller()
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc

    @staticmethod
    async def invoke(function, *args, **kwargs):
        try:
            return await asyncio.to_thread(function, *args, **kwargs)
        except AssetMissing as exc:
            raise HTTPException(404, str(exc)) from exc
        except (CreationConflict, AssetInUse) as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    async def page(self, query: str = "", offset: int = 0, limit: int = 40):
        return await self.invoke(self.service.page_assets, self.actor(), query=query, offset=offset, limit=limit)

    async def get(self, identity: str):
        return asset_record(await self.invoke(self.service.get_asset, self.actor(), identity))

    async def upload(self, request: Request, name: str, mode: str = "image"):
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > MAX_ASSET_BYTES:
                raise HTTPException(413, "素材图片最多 24 MB")
        asset = await self.invoke(self.service.save_image, self.actor(), bytes(raw), name, mode=mode)
        return asset_record(asset)

    async def from_gallery(self, payload: AssetFromGallery):
        caller = self.actor()
        data = await self.invoke(self.read_gallery, caller, payload.task_id)
        self.actor()
        return asset_record(await self.invoke(self.service.save_image, caller, data, payload.name, mode=payload.mode))

    async def update(self, identity: str, payload: AssetUpdate):
        changes = payload.model_dump(exclude_unset=True)
        revision = changes.pop("revision")
        asset = await self.invoke(self.service.update_metadata, self.actor(), identity,
                                  expected_revision=revision, **changes)
        return asset_record(asset)

    async def delete(self, identity: str, revision: int):
        removed = await self.invoke(self.service.delete_asset, self.actor(), identity, expected_revision=revision)
        return {"deleted": removed}

    async def image(self, identity: str, *, thumbnail: bool = False):
        _, data = await self.invoke(self.service.read_image, self.actor(), identity)
        if thumbnail:
            data = await self.invoke(self.thumbnail_image, data)
            return Response(data, media_type="image/webp", headers={"Cache-Control": "no-store"})
        media_type = "image/jpeg" if data.startswith(b"\xff\xd8\xff") else (
            "image/webp" if data.startswith(b"RIFF") else "image/png")
        return Response(data, media_type=media_type, headers={"Cache-Control": "no-store"})
