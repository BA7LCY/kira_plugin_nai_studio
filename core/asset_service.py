"""素材应用边界只接调用者、存储和图片校验，不接聊天事件。"""

from __future__ import annotations

import hashlib
import io
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .assets import (
    MAX_ASSET_BYTES,
    AssetMissing,
    CreationConflict,
    ImageAsset,
    asset_record,
    valid_identity,
    valid_revision,
)
from .invocation import CallerIdentity


def validate_original_image(data: bytes, validator: Callable[[bytes], object]) -> bytes:
    """保存原图只接受独立图片，校验器不能悄悄替换输入字节。"""
    if not isinstance(data, bytes) or not data or len(data) > MAX_ASSET_BYTES:
        raise ValueError("素材图片应为 1 字节至 24 MB")
    if data.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        raise ValueError("素材原图只支持独立的 PNG、JPEG 或 WEBP 文件")
    # 图片前缀不能掩盖末尾归档；只识别内存尾段，不读取归档正文。
    with io.BytesIO(data) as source:
        if zipfile.is_zipfile(source):
            raise ValueError("素材原图只支持独立的 PNG、JPEG 或 WEBP 文件")
    validated = validator(data)
    if not isinstance(validated, bytes) or validated != data:
        raise ValueError("素材原图只支持独立的 PNG、JPEG 或 WEBP 文件")
    return data


class AssetStore(Protocol):
    def get_asset(self, owner: str, identity: str) -> ImageAsset | None: ...

    def list_assets(self, owner: str, *, query: str = "", offset: int = 0, limit: int = 40) -> list[ImageAsset]: ...

    def resolve_asset(self, owner: str, selector: str) -> ImageAsset | None: ...

    def page_assets(self, owner: str, *, query: str = "", offset: int = 0, limit: int = 40) -> dict: ...

    def save_asset(self, asset: ImageAsset, *, expected_revision: int,
                   persist_image: Callable[[object], None] | None = None) -> ImageAsset: ...

    def delete_asset(self, owner: str, identity: str, *, expected_revision: int) -> bool: ...


class AssetImages(Protocol):
    def reference(self, owner: str, data: bytes, *, transaction=None) -> str: ...

    def reference_path(self, identity: str) -> Path: ...


class AssetService:
    def __init__(self, store: AssetStore, images: AssetImages, *, validate_image: Callable[[bytes], object],
                 image_dimensions: Callable[[bytes], tuple[int, int]], identity_factory: Callable[[], str] = lambda: uuid.uuid4().hex):
        self.store = store
        self.images = images
        self.validate_image = validate_image
        self.image_dimensions = image_dimensions
        self.identity_factory = identity_factory

    @staticmethod
    def _owner(caller):
        if not isinstance(caller, CallerIdentity):
            raise ValueError("素材调用者来源无效")
        return caller.owner

    def save_image(self, caller: CallerIdentity, data: bytes, name: str, *, identity: str | None = None,
                   expected_revision: int = 0, description: str = "", favorite: bool = False,
                   tags: tuple[str, ...] = (), mode: str = "image") -> ImageAsset:
        owner = self._owner(caller)
        valid_revision(expected_revision)
        if identity is not None:
            valid_identity(identity)
            previous = self.store.get_asset(owner, identity)
            if (previous.revision if previous else 0) != expected_revision:
                raise CreationConflict("素材已更新，请重新加载后保存")
        elif expected_revision != 0:
            raise CreationConflict("新素材的初始版本应为 0")
        validate_original_image(data, self.validate_image)
        width, height = self.image_dimensions(data)
        image_reference = hashlib.sha256(owner.encode() + data).hexdigest()
        asset = ImageAsset(identity if identity is not None else self.identity_factory(), owner, name,
                           image_reference, hashlib.sha256(data).hexdigest(), len(data), width, height,
                           description=description, favorite=favorite, tags=tags, mode=mode)

        def persist_image(db=None):
            stored_reference = self.images.reference(owner, data, transaction=db)
            if stored_reference != image_reference:
                raise ValueError("图片存储归属不一致")

        # 图片与素材记录共用当前写事务，写入失败直接向上报告，不重试。
        return self.store.save_asset(asset, expected_revision=expected_revision, persist_image=persist_image)

    def get_asset(self, caller: CallerIdentity, identity: str) -> ImageAsset:
        asset = self.store.get_asset(self._owner(caller), identity)
        if asset is None:
            raise AssetMissing("素材不存在或不属于当前用户")
        return asset

    def resolve_asset(self, caller: CallerIdentity, selector: str) -> ImageAsset:
        asset = self.store.resolve_asset(self._owner(caller), selector)
        if asset is None:
            raise AssetMissing("素材不存在或不属于当前用户")
        return asset

    def page_assets(self, caller: CallerIdentity, *, query: str = "", offset: int = 0, limit: int = 40) -> dict:
        page = self.store.page_assets(self._owner(caller), query=query, offset=offset, limit=limit)
        return {**page, "items": [asset_record(asset) for asset in page["items"]]}

    def read_image(self, caller: CallerIdentity, identity: str) -> tuple[ImageAsset, bytes]:
        asset = self.get_asset(caller, identity)
        try:
            with self.images.reference_path(asset.image_reference).open("rb") as source:
                data = source.read(MAX_ASSET_BYTES + 1)
        except OSError as exc:
            raise ValueError("素材原图已丢失或无法读取") from exc
        if len(data) != asset.byte_size or hashlib.sha256(data).hexdigest() != asset.image_digest:
            raise ValueError("素材原图已改变，请重新保存")
        validate_original_image(data, self.validate_image)
        return asset, data

    def list_assets(self, caller: CallerIdentity, *, query: str = "", offset: int = 0, limit: int = 40) -> list[ImageAsset]:
        return self.store.list_assets(self._owner(caller), query=query, offset=offset, limit=limit)

    def update_metadata(self, caller: CallerIdentity, identity: str, *, expected_revision: int, **changes) -> ImageAsset:
        if set(changes) - {"name", "description", "favorite", "tags", "mode"}:
            raise ValueError("素材身份和图片不能通过名称编辑改变")
        asset = replace(self.get_asset(caller, identity), **changes)
        return self.store.save_asset(asset, expected_revision=expected_revision)

    def delete_asset(self, caller: CallerIdentity, identity: str, *, expected_revision: int) -> bool:
        return self.store.delete_asset(self._owner(caller), identity, expected_revision=expected_revision)
