"""HTTP layer for resumable chunked uploads and disk-backed exports."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from pathlib import Path
from urllib.parse import quote

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from .invocation import CallerIdentity
from .transfer_store import COPY_BUFFER, TransferStore

logger = logging.getLogger(__name__)


def _file_sha256(path, limit=None):
    digest = hashlib.sha256()
    total = 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(COPY_BUFFER)
            if not block:
                break
            total += len(block)
            if limit is not None and total > limit:
                raise ValueError("文件超过允许的大小")
            digest.update(block)
    return digest.hexdigest()


def _content_disposition(filename):
    ascii_name = "".join(ch if 32 <= ord(ch) < 127 and ch not in '"\\' else "_" for ch in filename)
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"


def _parse_range(header, size):
    if not header:
        return None
    value = header.strip()
    if not value.lower().startswith("bytes="):
        raise ValueError("只支持 bytes 范围")
    spec = value[6:].strip()
    if "," in spec or "-" not in spec:
        raise ValueError("只支持单个字节范围")
    start_text, end_text = spec.split("-", 1)
    try:
        if not start_text:
            suffix = int(end_text)
            if suffix <= 0:
                raise ValueError
            start = max(0, size - suffix)
            end = size - 1
        else:
            start = int(start_text)
            end = int(end_text) if end_text else size - 1
    except ValueError as exc:
        raise ValueError("范围格式无效") from exc
    if size <= 0 or start < 0 or start >= size:
        raise ValueError("范围超出文件大小")
    end = min(end, size - 1)
    if end < start:
        raise ValueError("范围结束小于开始")
    return start, end


class RangedDownload(StreamingResponse):
    """Stream a file range and always close the descriptor on disconnect."""

    def __init__(self, path: Path, start: int, end: int, media_type: str, headers: dict):
        self._file = open(path, "rb")
        self._file.seek(start)
        self._remaining = end - start + 1

        async def chunks():
            try:
                while self._remaining > 0:
                    block = await asyncio.to_thread(
                        self._file.read, min(COPY_BUFFER, self._remaining)
                    )
                    if not block:
                        break
                    self._remaining -= len(block)
                    yield block
            finally:
                try:
                    self._file.close()
                except OSError:
                    pass

        super().__init__(chunks(), media_type=media_type, headers=headers)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                self._file.close()
            except OSError:
                pass


class TransferAPI:
    """Owns live tasks and exposes persistence through TransferStore."""

    def __init__(self, store: TransferStore, caller, *, builders, commits, max_sizes=None):
        self.store = store
        self._caller = caller
        self.builders = dict(builders)
        self.commits = dict(commits)
        self.max_sizes = dict(max_sizes or {})
        self._locks = {}
        self._semaphores = {}
        self._tasks = {}
        self._last_cleanup = 0.0

    def actor(self) -> CallerIdentity:
        try:
            caller = self._caller()
            if not isinstance(caller, CallerIdentity):
                raise ValueError("传输调用者来源无效")
            return caller
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc

    @staticmethod
    def _check_owner(meta, caller):
        if meta.get("owner") != caller.owner:
            raise HTTPException(404, "传输会话不存在")

    def _lock(self, identity):
        lock = self._locks.get(identity)
        if lock is None:
            lock = self._locks[identity] = asyncio.Lock()
        return lock

    def _semaphore(self, identity):
        semaphore = self._semaphores.get(identity)
        if semaphore is None:
            semaphore = self._semaphores[identity] = asyncio.Semaphore(4)
        return semaphore

    async def cleanup_periodically(self, interval=1800):
        while True:
            await asyncio.sleep(interval)
            try:
                await asyncio.to_thread(self.store.cleanup)
            except Exception:
                logger.exception("传输临时文件定时清理失败")

    async def _cleanup_if_due(self):
        now = time.time()
        if now - self._last_cleanup < 300:
            return
        self._last_cleanup = now
        try:
            await asyncio.to_thread(self.store.cleanup)
        except OSError:
            logger.warning("传输临时文件清理失败", exc_info=True)

    @staticmethod
    async def _shielded(awaitable):
        """Wait for a worker even when the HTTP request is cancelled."""
        task = asyncio.ensure_future(awaitable)
        cancelled = None
        try:
            while True:
                try:
                    result = await asyncio.shield(task)
                    break
                except asyncio.CancelledError as exc:
                    cancelled = exc
                    if task.done():
                        result = task.result()
                        break
        finally:
            if cancelled is None and not task.done():
                task.cancel()
        if cancelled is not None:
            raise _CancelledWithResult(cancelled, result)
        return result

    # ---- uploads -----------------------------------------------------

    async def create_upload(self, payload: dict):
        caller = self.actor()
        await self._cleanup_if_due()
        if not isinstance(payload, dict):
            raise HTTPException(422, "上传参数格式无效")
        kind = payload.get("kind")
        if kind not in self.commits:
            raise HTTPException(422, "不支持的上传类型")
        try:
            status = await asyncio.to_thread(
                self.store.create_upload,
                caller.owner,
                kind,
                payload.get("filename", ""),
                payload.get("size"),
                chunk_size=payload.get("chunk_size"),
                sha256=payload.get("sha256"),
                options=payload.get("options"),
                max_size=self.max_sizes.get(kind),
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(503, "无法创建上传会话，请检查磁盘空间") from exc
        return status

    async def upload_status(self, identity: str):
        caller = self.actor()
        try:
            meta = await asyncio.to_thread(self.store.upload_meta, identity)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        self._check_owner(meta, caller)
        return self.store.upload_status(meta)

    async def list_uploads(self, kind=None):
        caller = self.actor()
        await self._cleanup_if_due()
        items = await asyncio.to_thread(self.store.list_uploads, caller.owner, kind)
        return {"items": items}

    async def upload_chunk(self, identity: str, index: int, request: Request,
                           chunk_sha256: str | None = None):
        caller = self.actor()
        try:
            meta = await asyncio.to_thread(self.store.upload_meta, identity)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        self._check_owner(meta, caller)
        if meta.get("state") == "committed":
            return self.store.upload_status(meta)
        if meta.get("state") == "committing":
            raise HTTPException(409, "上传正在提交，请稍候")
        if meta.get("state") == "failed":
            raise HTTPException(409, "上传已失败，请删除后重新开始")
        try:
            expected = self.store.expected_chunk_size(meta, index)
        except IndexError as exc:
            raise HTTPException(422, str(exc)) from exc
        temp = await asyncio.to_thread(self.store.upload_chunk_temp, identity, index)
        received = 0
        digest = hashlib.sha256() if chunk_sha256 else None
        try:
            async with self._semaphore(identity):
                with open(temp, "wb") as out:
                    async for block in request.stream():
                        if not block:
                            continue
                        received += len(block)
                        if received > expected:
                            raise HTTPException(413, "分块内容超过声明大小")
                        out.write(block)
                        if digest is not None:
                            digest.update(block)
                    out.flush()
                    os.fsync(out.fileno())
                if received != expected:
                    raise HTTPException(400, "分块内容小于声明大小，请重试该块")
                supplied = None
                if digest is not None:
                    supplied = digest.hexdigest()
                    if chunk_sha256.strip().lower() != supplied:
                        raise HTTPException(422, "分块摘要校验失败")
                async with self._lock(identity):
                    # The state can change while this request waits for the
                    # merge lock. Re-read it so a completed or failed commit is
                    # never revived by a late chunk.
                    try:
                        current = await asyncio.to_thread(self.store.upload_meta, identity)
                    except KeyError as exc:
                        raise HTTPException(404, str(exc)) from exc
                    self._check_owner(current, caller)
                    state = current.get("state")
                    if state == "committed":
                        return self.store.upload_status(current)
                    if state == "committing":
                        raise HTTPException(409, "上传正在提交，请稍候")
                    if state == "failed":
                        raise HTTPException(409, "上传已失败，请删除后重新开始")
                    status = await asyncio.to_thread(
                        self.store.merge_chunk,
                        identity,
                        index,
                        temp,
                        chunk_sha256=supplied,
                    )
                return status
        except HTTPException:
            raise
        except OSError as exc:
            raise HTTPException(503, "分块写入失败，请检查磁盘空间") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            try:
                temp.unlink()
            except OSError:
                pass

    async def commit_upload(self, identity: str):
        caller = self.actor()
        async with self._lock(identity):
            try:
                meta = await asyncio.to_thread(self.store.upload_meta, identity)
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            self._check_owner(meta, caller)
            state = meta.get("state")
            if state == "committed":
                return self.store.upload_status(meta)
            if state == "committing":
                raise HTTPException(409, "上传正在提交，请稍候再查询结果")
            if state == "failed":
                raise HTTPException(409, "上传已失败，请删除后重新开始")
            status = self.store.upload_status(meta)
            if state != "ready":
                raise HTTPException(409, {
                    "message": "分块尚未上传完整",
                    "next": status.get("next"),
                    "completed": status.get("completed", []),
                })
            path = await asyncio.to_thread(self.store.upload_file, identity)
            if meta.get("sha256"):
                try:
                    actual = await asyncio.to_thread(_file_sha256, path)
                except OSError as exc:
                    raise HTTPException(503, "读取上传文件失败") from exc
                if actual != meta["sha256"]:
                    await asyncio.to_thread(
                        self.store.mark_upload_failed, identity, "整文件摘要校验失败"
                    )
                    raise HTTPException(422, "整文件摘要校验失败，请重新上传")
            try:
                await asyncio.to_thread(self.store.mark_upload_committing, identity)
            except OSError as exc:
                raise HTTPException(503, "无法保存提交状态，请检查磁盘空间") from exc
            commit = self.commits[meta["kind"]]
            try:
                result = await self._commit_worker(commit, meta, path, caller)
            except _CancelledWithResult as cancelled:
                result = cancelled.result
                try:
                    await asyncio.to_thread(self.store.mark_upload_committed, identity, result)
                except Exception:
                    logger.exception("取消请求后保存提交结果失败")
                raise cancelled.cancelled
            except HTTPException as exc:
                message = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
                await asyncio.to_thread(self.store.mark_upload_failed, identity, message)
                raise
            except ValueError as exc:
                await asyncio.to_thread(self.store.mark_upload_failed, identity, str(exc))
                raise HTTPException(422, str(exc)) from exc
            except OSError as exc:
                await asyncio.to_thread(
                    self.store.mark_upload_failed, identity, "导入文件读写失败，请检查磁盘空间"
                )
                raise HTTPException(503, "导入文件读写失败，请检查磁盘空间") from exc
            except Exception as exc:
                logger.exception("传输提交失败")
                await asyncio.to_thread(self.store.mark_upload_failed, identity, "提交失败，请查看插件日志")
                raise HTTPException(500, "提交失败，请查看插件日志") from exc
            return await asyncio.to_thread(
                self.store.mark_upload_committed, identity, result
            )

    async def _commit_worker(self, commit, meta, path, caller):
        task = asyncio.ensure_future(commit(meta, path, caller))
        cancelled = None
        try:
            while True:
                try:
                    result = await asyncio.shield(task)
                    break
                except asyncio.CancelledError as exc:
                    cancelled = exc
                    if task.done():
                        result = task.result()
                        break
        finally:
            if cancelled is None and not task.done():
                task.cancel()
        if cancelled is not None:
            raise _CancelledWithResult(cancelled, result)
        return result

    async def delete_upload(self, identity: str):
        caller = self.actor()
        async with self._lock(identity):
            try:
                meta = await asyncio.to_thread(self.store.upload_meta, identity)
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            self._check_owner(meta, caller)
            if meta.get("state") == "committing":
                raise HTTPException(409, "上传正在提交，不能删除")
            await asyncio.to_thread(self.store.delete_upload, identity)
        self._locks.pop(identity, None)
        self._semaphores.pop(identity, None)
        return {"deleted": True}

    # ---- exports -----------------------------------------------------

    def _schedule_export(self, identity, caller):
        task = self._tasks.get(identity)
        if task is not None and not task.done():
            return
        task = asyncio.create_task(self._run_export(identity, caller))
        self._tasks[identity] = task

        def finished(done, key=identity):
            if self._tasks.get(key) is done:
                self._tasks.pop(key, None)
            try:
                done.result()
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("导出任务异常")

        task.add_done_callback(finished)

    async def _run_export(self, identity, caller):
        cancelled = None
        try:
            meta = await asyncio.to_thread(self.store.export_meta, identity)
            if meta.get("state") in {"completed", "failed"}:
                return
            meta = await asyncio.to_thread(self.store.mark_export_running, identity)
            path = self.store.export_build_path(identity)
            builder = self.builders.get(meta["kind"])
            if builder is None:
                raise ValueError("不支持的导出类型")
            options = meta.get("options") or {}
            worker = asyncio.ensure_future(
                asyncio.to_thread(builder, options, path, caller)
            )
            try:
                while True:
                    try:
                        result = await asyncio.shield(worker)
                        break
                    except asyncio.CancelledError as exc:
                        cancelled = exc
                        if worker.done():
                            result = worker.result()
                            break
            finally:
                if cancelled is None and not worker.done():
                    worker.cancel()
            size = path.stat().st_size
            digest = await asyncio.to_thread(_file_sha256, path)
            etag = f'"{digest[:32]}-{size}"'
            await asyncio.to_thread(
                self.store.mark_export_completed,
                identity,
                size,
                digest,
                etag,
                result if isinstance(result, dict) else None,
            )
        except HTTPException as exc:
            message = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
            await asyncio.to_thread(self.store.mark_export_failed, identity, message)
        except ValueError as exc:
            await asyncio.to_thread(self.store.mark_export_failed, identity, str(exc))
        except OSError:
            logger.exception("导出文件写入失败")
            await asyncio.to_thread(
                self.store.mark_export_failed, identity, "导出文件写入失败，请检查本机磁盘空间"
            )
        except Exception:
            logger.exception("导出任务失败")
            await asyncio.to_thread(self.store.mark_export_failed, identity, "导出失败，请查看插件日志")
        finally:
            if cancelled is not None:
                raise cancelled

    async def create_export(self, payload: dict):
        caller = self.actor()
        await self._cleanup_if_due()
        if not isinstance(payload, dict):
            raise HTTPException(422, "导出参数格式无效")
        kind = payload.get("kind")
        if kind not in self.builders:
            raise HTTPException(422, "不支持的导出类型")
        options = payload.get("options") or {}
        if not isinstance(options, dict):
            raise HTTPException(422, "导出选项格式无效")
        filename = payload.get("filename") or ""
        try:
            status = await asyncio.to_thread(
                self.store.create_export, caller.owner, kind, filename, options
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(503, "无法创建导出任务，请检查磁盘空间") from exc
        self._schedule_export(status["id"], caller)
        return status

    async def export_status(self, identity: str):
        caller = self.actor()
        try:
            meta = await asyncio.to_thread(self.store.export_meta, identity)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        self._check_owner(meta, caller)
        if meta.get("state") in {"queued", "running"}:
            if meta.get("state") == "running" and identity not in self._tasks:
                meta = await asyncio.to_thread(self.store.reset_export_for_retry, identity)
            self._schedule_export(identity, caller)
            meta = await asyncio.to_thread(self.store.export_meta, identity)
        return self.store.export_status(meta)

    async def list_exports(self, kind=None):
        caller = self.actor()
        await self._cleanup_if_due()
        items = await asyncio.to_thread(self.store.list_exports, caller.owner, kind)
        for item in items:
            if item["state"] in {"queued", "running"}:
                self._schedule_export(item["id"], caller)
        return {"items": items}

    async def retry_export(self, identity: str):
        caller = self.actor()
        try:
            meta = await asyncio.to_thread(self.store.export_meta, identity)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        self._check_owner(meta, caller)
        if meta.get("state") == "failed":
            meta = await asyncio.to_thread(self.store.reset_export_for_retry, identity)
        self._schedule_export(identity, caller)
        return self.store.export_status(meta)

    async def delete_export(self, identity: str):
        caller = self.actor()
        try:
            meta = await asyncio.to_thread(self.store.export_meta, identity)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        self._check_owner(meta, caller)
        task = self._tasks.get(identity)
        pending = meta.get("state") not in {"completed", "failed"}
        if meta.get("state") == "running" or (pending and task is not None and not task.done()):
            raise HTTPException(409, "导出仍在进行，请等待完成")
        await asyncio.to_thread(self.store.delete_export, identity)
        return {"deleted": True}

    async def download_export(self, identity: str, request: Request):
        caller = self.actor()
        try:
            meta = await asyncio.to_thread(self.store.export_meta, identity)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        self._check_owner(meta, caller)
        if meta.get("state") != "completed":
            raise HTTPException(409, "导出尚未完成")
        path = self.store.export_artifact_path(identity)
        try:
            size = path.stat().st_size
        except FileNotFoundError as exc:
            raise HTTPException(404, "导出文件已过期或被清理") from exc
        range_header = request.headers.get("range")
        try:
            selected = _parse_range(range_header, size)
        except ValueError as exc:
            raise HTTPException(416, str(exc), headers={"Content-Range": f"bytes */{size}"}) from exc
        start, end = selected if selected is not None else (0, size - 1)
        etag = meta.get("etag") or f'"{meta.get("sha256", "")[:32]}-{size}"'
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(end - start + 1),
            "Content-Disposition": _content_disposition(meta.get("filename", "export.bin")),
            "ETag": etag,
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        }
        media_type = "application/json" if meta.get("filename", "").lower().endswith(".json") else "application/zip"
        if selected is not None:
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            status_code = 206
        else:
            status_code = 200
        try:
            response = RangedDownload(path, start, end, media_type, headers)
        except FileNotFoundError as exc:
            raise HTTPException(404, "导出文件已过期或被清理") from exc
        response.status_code = status_code
        return response


class _CancelledWithResult(Exception):
    def __init__(self, cancelled, result):
        self.cancelled = cancelled
        self.result = result
