"""图库归档记录；原字节单独装包，恢复记录不携带执行或投递能力。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .assets import (
    MAX_ASSET_BYTES,
    MAX_ASSET_PIXELS,
    valid_digest,
    valid_identity,
    valid_owner,
    valid_timestamp,
)
from .backup_blobs import BackupBlob
from .domain import ImageRequest

MAX_GALLERY_RECORD_BYTES = 256 * 1024
REQUEST_FIELDS = frozenset(ImageRequest.__dataclass_fields__)
METADATA_FIELDS = frozenset(
    {
        "prompt",
        "negative_prompt",
        "seed",
        "steps",
        "scale",
        "sampler",
        "width",
        "height",
        "model",
        "source",
    }
)
INDEX_FIELDS = frozenset(
    {
        "id",
        "owner",
        "created",
        "favorite",
        "batch",
        "request",
        "image_metadata",
        "seed",
        "provider",
        "fallback_from",
    }
)
_SECRET_FIELDS = frozenset(
    {
        "key",
        "keys",
        "apikey",
        "token",
        "accesstoken",
        "refreshtoken",
        "secret",
        "password",
        "authorization",
        "auth",
        "cookie",
        "credentials",
        "credential",
        "proxy",
        "bearer",
    }
)


def _json_object(value: object, label: str, *, allowed: frozenset[str] | None = None) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"图库{label}应为对象")
    if allowed is not None and set(value) - allowed:
        raise ValueError(f"图库{label}含未知字段")
    stack = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > 16:
            raise ValueError("图库索引层级过深")
        if isinstance(node, dict):
            for key, child in node.items():
                if (
                    not isinstance(key, str)
                    or re.sub(r"[^a-z0-9]", "", key.lower()) in _SECRET_FIELDS
                ):
                    raise ValueError("图库索引不能包含认证字段")
                stack.append((child, depth + 1))
        elif isinstance(node, (list, tuple)):
            stack.extend((child, depth + 1) for child in node)
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if len(text.encode("utf-8")) > MAX_GALLERY_RECORD_BYTES:
            raise ValueError("图库单条索引超过大小限制")
        return json.loads(text)
    except (TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("图库索引不是有效JSON对象") from exc


def gallery_index_record(job: dict) -> dict:
    """只导出索引字段，不携带会话地址、投递目标、失败日志或运行时配置。"""
    if not isinstance(job, dict):
        raise ValueError("图库索引记录无效")
    request = job.get("request") if isinstance(job.get("request"), dict) else {}
    metadata = job.get("image_metadata") if isinstance(job.get("image_metadata"), dict) else {}
    return {
        "id": job.get("id"),
        "owner": job.get("owner"),
        "created": job.get("created", 0),
        "favorite": job.get("favorite", False),
        "batch": job.get("batch") or "",
        "request": {key: value for key, value in request.items() if key in REQUEST_FIELDS},
        "image_metadata": {key: value for key, value in metadata.items() if key in METADATA_FIELDS},
        "seed": job.get("seed", request.get("seed", 0)) or 0,
        "provider": job.get("provider") or "",
        "fallback_from": job.get("fallback_from") or "",
    }


@dataclass(frozen=True, slots=True)
class GalleryImage:
    id: str
    owner: str
    created: float
    favorite: bool
    batch: str
    request: dict
    image_metadata: dict
    seed: int
    provider: str
    fallback_from: str
    image_digest: str
    byte_size: int
    width: int
    height: int

    def __post_init__(self):
        valid_identity(self.id)
        valid_owner(self.owner)
        valid_timestamp(self.created)
        valid_digest(self.image_digest)
        if type(self.favorite) is not bool:
            raise ValueError("图库收藏标记需为布尔值")
        for value, maximum in ((self.batch, 80), (self.provider, 200), (self.fallback_from, 200)):
            if not isinstance(value, str) or len(value) > maximum or "\0" in value:
                raise ValueError("图库批次或接口信息无效")
        if type(self.seed) is not int or not -1 <= self.seed <= 4294967295:
            raise ValueError("图库种子无效")
        if type(self.byte_size) is not int or not 1 <= self.byte_size <= MAX_ASSET_BYTES:
            raise ValueError("图库原图大小应为1字节至24MB")
        if any(type(value) is not int or value < 1 for value in (self.width, self.height)):
            raise ValueError("图库原图尺寸无效")
        if self.width * self.height > MAX_ASSET_PIXELS:
            raise ValueError("图库原图超过2400万像素")
        object.__setattr__(
            self, "request", _json_object(self.request, "参数", allowed=REQUEST_FIELDS)
        )
        object.__setattr__(
            self,
            "image_metadata",
            _json_object(self.image_metadata, "图片元数据", allowed=METADATA_FIELDS),
        )
        if (
            len(json.dumps(asdict(self), ensure_ascii=False, allow_nan=False).encode("utf-8"))
            > MAX_GALLERY_RECORD_BYTES
        ):
            raise ValueError("图库单条索引超过大小限制")

    @classmethod
    def from_index(cls, index: dict, data: bytes, size: tuple[int, int]) -> GalleryImage:
        if not isinstance(index, dict) or set(index) != INDEX_FIELDS:
            raise ValueError("图库索引字段不完整或含未知字段")
        if not isinstance(data, bytes):
            raise ValueError("图库原图应为字节")
        return cls(
            **index,
            image_digest=hashlib.sha256(data).hexdigest(),
            byte_size=len(data),
            width=size[0],
            height=size[1],
        )

    @classmethod
    def from_record(cls, record: dict) -> GalleryImage:
        if not isinstance(record, dict) or set(record) != set(cls.__dataclass_fields__):
            raise ValueError("图库备份记录字段不完整或含未知字段")
        return cls(**record)

    def record(self) -> dict:
        return asdict(self)

    def restored_job(self, identity: str, timestamp: float) -> dict:
        """归属与原时间保留；只生成图库历史行，不恢复队列状态或可信投递目标。"""
        valid_identity(identity)
        valid_timestamp(timestamp)
        return {
            "id": identity,
            "owner": self.owner,
            "created": self.created,
            "favorite": self.favorite,
            "batch": self.batch,
            "request": dict(self.request),
            "image_metadata": dict(self.image_metadata),
            "seed": self.seed,
            "provider": self.provider,
            "fallback_from": self.fallback_from,
            "state": "done",
            "source": "gallery-backup",
            "gallery_restore": True,
            "generated": True,
            "request_started": False,
            "image_saved": True,
            "updated": timestamp,
            "finished": timestamp,
            "count": 1,
            "notes": ["从备份恢复图库；没有请求接口，也没有发送消息"],
        }


class GalleryPort(Protocol):
    def gallery_index(self, identity: str) -> dict | None: ...

    def gallery_snapshot(self, *, maximum: int, document_bytes: int) -> tuple[dict, ...]: ...

    def image_path(self, identity: str) -> Path: ...

    def restore_gallery(
        self, records: tuple[tuple[GalleryImage, bytes | BackupBlob], ...], *, transaction: sqlite3.Connection
    ) -> tuple[tuple[str, str], ...]: ...
