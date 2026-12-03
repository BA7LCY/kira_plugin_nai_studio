"""命名图片的不可变记录；名称、归属和真实字节摘要分开保存。"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

MAX_ASSET_BYTES = 24 * 1024 * 1024
MAX_ASSET_PIXELS = 24_000_000


class CreationConflict(ValueError):
    """当前版本已经改变，不接受覆盖写入。"""


class AssetMissing(ValueError):
    """素材不存在或不属于当前调用者。"""


class AssetInUse(ValueError):
    """仍被其它记录使用的素材不能直接删除。"""


def valid_owner(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 128 or "\0" in value:
        raise ValueError("素材归属无效")
    return value


def valid_identity(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
        raise ValueError("素材 ID 无效")
    return value


def valid_digest(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("图片摘要无效")
    return value


def valid_revision(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("素材版本应为非负整数")
    return value


def valid_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("素材时间无效")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0:
        raise ValueError("素材时间无效")
    return float(value)


@dataclass(frozen=True, slots=True)
class ImageAsset:
    id: str
    owner: str
    name: str
    image_reference: str
    image_digest: str
    byte_size: int
    width: int
    height: int
    description: str = ""
    favorite: bool = False
    tags: tuple[str, ...] = ()
    mode: str = "image"
    revision: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0

    def __post_init__(self):
        valid_identity(self.id)
        valid_owner(self.owner)
        valid_digest(self.image_reference)
        valid_digest(self.image_digest)
        valid_revision(self.revision)
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name.strip()) > 120:
            raise ValueError("素材名称应为 1-120 字符")
        object.__setattr__(self, "name", self.name.strip())
        if not isinstance(self.description, str) or len(self.description) > 4000:
            raise ValueError("素材说明最多 4000 字符")
        if type(self.favorite) is not bool:
            raise ValueError("收藏标记需为布尔值")
        if not isinstance(self.mode, str) or self.mode not in {"image", "vibe", "director"}:
            raise ValueError("素材用法应为图生图、风格或人物")
        if not isinstance(self.tags, (tuple, list)) or len(self.tags) > 32:
            raise ValueError("素材标签最多 32 项")
        if any(not isinstance(tag, str) or not tag.strip() or len(tag.strip()) > 40 for tag in self.tags):
            raise ValueError("素材标签应为 1-40 字符")
        object.__setattr__(self, "tags", tuple(dict.fromkeys(tag.strip() for tag in self.tags)))
        if type(self.byte_size) is not int or not 1 <= self.byte_size <= MAX_ASSET_BYTES:
            raise ValueError("素材图片大小应为 1 字节至 24 MB")
        if any(type(value) is not int or value < 1 for value in (self.width, self.height)):
            raise ValueError("素材图片尺寸无效")
        if self.width * self.height > MAX_ASSET_PIXELS:
            raise ValueError("素材图片超过 2400 万像素")
        for value in (self.created_at, self.updated_at):
            valid_timestamp(value)


def asset_record(asset: ImageAsset) -> dict:
    """入口共用公开字段，不返回内部归属和磁盘地址。"""
    return {
        "id": asset.id, "name": asset.name, "description": asset.description,
        "favorite": asset.favorite, "tags": list(asset.tags), "mode": asset.mode,
        "width": asset.width, "height": asset.height, "byte_size": asset.byte_size,
        "revision": asset.revision, "created_at": asset.created_at, "updated_at": asset.updated_at,
    }


@dataclass(frozen=True, slots=True)
class AssetUse:
    kind: str
    source_id: str

    def __post_init__(self):
        if not isinstance(self.kind, str) or self.kind not in {"recipe", "task"}:
            raise ValueError("素材关联类型无效")
        valid_identity(self.source_id)
