"""按原图标识合并并发上传，持久记录独立于业务任务和可移植备份。"""

import asyncio
import hashlib
import json
import secrets
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .upload_transport import (
    Retryable,
    UnknownUpload,
    UploadError,
    needs_image_fields,
    upload,
    valid_url,
    validate,
)

_LEGACY_MASK = "••••••••"
_UPLOAD_FIELDS = {
    "url": ("auth_value", "headers", "params"),
    "endpoint": ("access_key", "secret_key"),
}


def merge_config(incoming, current):
    """兼容旧页面的掩码；更换服务时不自动沿用原服务的凭据。"""
    previous = current.get("upload", {})
    value = incoming.get("upload", previous)
    if not isinstance(value, dict):
        raise ValueError("上传配置需为对象")
    values = dict(value)
    for address, keys in _UPLOAD_FIELDS.items():
        new_url = values.get(address, "")
        if not isinstance(new_url, str):
            raise ValueError("上传地址需为文本")
        changed = urlsplit(new_url)[:2] != urlsplit(previous.get(address, ""))[:2]
        for key in keys:
            saved = previous.get(key, "")
            if values.get(key) == _LEGACY_MASK:
                values[key] = saved
            if changed and saved and values.get(key) == saved:
                raise ValueError("更换上传服务地址时请重新填写或清空对应凭据和额外参数")
    return {**incoming, "upload": values}


def destination(cfg):
    keys = (
        ("endpoint", "bucket", "prefix", "public_url", "region")
        if cfg["backend"] == "s3"
        else ("url", "link_prefix")
    )
    return hashlib.sha256(
        json.dumps([cfg["backend"], *(cfg[k] for k in keys)]).encode()
    ).hexdigest()


def policy(cfg):
    if not cfg.get("enabled"):
        return {"delivery_mode": "image", "upload_target": ""}
    return {"delivery_mode": cfg["delivery"], "upload_target": destination(cfg)}


class UploadQueue:
    def __init__(self, root, config, log, *, transport=upload, capacity=64):
        self.path = Path(root) / "upload-results.sqlite3"
        self.config, self.log, self.transport = config, log, transport
        self.capacity = capacity
        self.pending = {}
        self.buffered = 0
        self.closed = False
        self.slots = asyncio.Semaphore(config().get("concurrency", 2))

    def _record(self, identity, target, state=None, url=""):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS uploads (id TEXT, target TEXT, state TEXT, url TEXT, "
                "updated REAL, PRIMARY KEY(id,target))"
            )
            if state is None:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT state,url FROM uploads WHERE id=? AND target=?", (identity, target)
                ).fetchone()
                if row and row[0] != "failed":
                    return row
                state = "pending"
            db.execute(
                "INSERT OR REPLACE INTO uploads VALUES (?,?,?,?,?)",
                (identity, target, state, url, time.time()),
            )

    def schedule(self, identity, target, read, *, size=0, metadata=None):
        key = (identity, target)
        if self.closed or not target:
            raise UploadError("自动上传已关闭")
        if key in self.pending:
            return self.pending[key]
        if len(self.pending) >= self.capacity or self.buffered + size > 128 * 1024 * 1024:
            raise UploadError("上传队列已满，原图已保存在本地")
        cfg = dict(self.config())
        if not cfg.get("enabled") or destination(cfg) != target:
            raise UploadError("上传配置已改变，未向其他服务发送原图")
        task = asyncio.create_task(self._run(identity, target, read, cfg, metadata))
        self.pending[key] = task
        self.buffered += size

        def finished(done):
            self.buffered -= size
            self.pending.pop(key, None)
            if not done.cancelled() and done.exception() is not None:
                self.log.warning("后台上传未完成，类型=%s", type(done.exception()).__name__)

        task.add_done_callback(finished)
        return task

    async def _run(self, identity, target, read, cfg, metadata):
        async with self.slots:
            try:
                validate(cfg)
                row = await asyncio.to_thread(self._record, identity, target)
                if row:
                    if row[0] == "done":
                        return valid_url(row[1])
                    raise UnknownUpload("上次上传结果不明，请核对图床；未重复上传")
                return await self._transfer(identity, target, read, cfg, metadata)
            except UploadError:
                raise
            except Exception:
                raise UnknownUpload("上传记录无法确认，未发送原图") from None

    async def _transfer(self, identity, target, read, cfg, metadata):
        try:
            data = await asyncio.to_thread(read)
            if data.startswith(b"\xff\xd8"):
                suffix, mime = ".jpg", "image/jpeg"
            elif data[8:12] == b"WEBP":
                suffix, mime = ".webp", "image/webp"
            elif data.startswith(b"\x89PNG"):
                suffix, mime = ".png", "image/png"
            else:
                raise UploadError("本地原图格式不支持")
            extra = {}
            if metadata is not None and needs_image_fields(cfg):
                # 去重后才读取原图参数，同一次上传的有限重试共用这份快照。
                try:
                    extra["image_fields"] = await asyncio.to_thread(metadata, data)
                except Exception:
                    self.log.warning("原图参数不可读，已省略动态表单字段")
            date = datetime.now(timezone.utc).strftime("%Y%m%d")
            key = "/".join(
                filter(None, (cfg["prefix"].strip("/"), date, secrets.token_hex(16) + suffix))
            )
            for attempt in range(cfg["retries"] + 1):
                current = self.config()
                if not current.get("enabled") or destination(current) != target:
                    raise UploadError("上传配置已改变，未继续上传")
                try:
                    link = await self.transport(cfg, key, data, mime, **extra)
                    break
                except Retryable:
                    if attempt == cfg["retries"]:
                        raise
                    await asyncio.sleep(2**attempt)
        except UnknownUpload:
            raise
        except UploadError:
            await asyncio.to_thread(self._record, identity, target, "failed")
            raise
        except FileNotFoundError:
            await asyncio.to_thread(self._record, identity, target, "failed")
            raise UploadError("没有可上传的本地原图") from None
        await asyncio.to_thread(self._record, identity, target, "done", valid_url(link))
        return link

    async def close(self):
        self.closed = True
        tasks = tuple(self.pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
