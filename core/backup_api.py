"""备份接口限制传输大小，归属和导入规则由同一应用服务执行。"""

from __future__ import annotations

import asyncio
import io
import tempfile
from collections.abc import Callable, Sequence

from fastapi import HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from .assets import AssetInUse, CreationConflict
from .backup_blobs import BLOCK_SIZE
from .backup_format import BACKUP_SECTIONS
from .backup_repository import ImportOutcome
from .backup_service import DEFAULT_SECTIONS, BackupImportResult, BackupService
from .invocation import CallerIdentity
from .transfer_exports import TRANSFER_BACKUP_LIMITS

# 段说明直接给设置页和接口自检用，顺序与备份格式层的段顺序一致。
SECTION_LABELS = {
    "assets": "素材原图，导入后另存为新记录",
    "recipes": "创作方案，导出时连同引用的素材",
    "presets": "预设与分类预设，导入时同名跳过、重名改名",
    "settings": "插件设置，不含连接密钥",
    "connections": "连接清单，只含名称、协议、地址和顺序",
    "gallery": "整个图库原图与索引，保原归属；只追加，不恢复待执行任务",
}


def _temporary_file():
    try:
        return tempfile.TemporaryFile()
    except OSError as exc:
        raise HTTPException(503, "无法准备备份临时文件，请检查本机磁盘空间") from exc


class BackupDownload(StreamingResponse):
    """响应拥有匿名临时文件，完成、断开或响应失败都会关闭。"""

    def __init__(self, source, size, headers):
        self.source = source
        super().__init__(iter(lambda: source.read(BLOCK_SIZE), b""), media_type="application/zip",
                         headers={**headers, "Content-Length": str(size)})

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.source.close()


class BackupAPI:
    def __init__(self, service: BackupService, caller: Callable[[], CallerIdentity]):
        self.service = service
        self._caller = caller
        self.transfer = asyncio.Lock()

    def actor(self) -> CallerIdentity:
        try:
            caller = self._caller()
            if not isinstance(caller, CallerIdentity):
                raise ValueError("备份调用者来源无效")
            return caller
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc

    def check(self, caller: CallerIdentity) -> None:
        if self.actor() != caller:
            raise HTTPException(503, "备份调用者已变化，请重新操作")

    @staticmethod
    def sections(value: str | Sequence[str] | None) -> tuple[str, ...] | None:
        """整理查询参数里的段；留空返回 None，表示沿用默认的素材与方案。"""
        if value is None:
            return None
        if isinstance(value, str):
            items = [part for chunk in value.split(",") for part in chunk.split()]
        elif isinstance(value, (tuple, list)):
            items = [str(part).strip() for part in value if str(part).strip()]
        else:
            raise HTTPException(422, "备份段参数需为逗号分隔的文本")
        if not items:
            return None
        unknown = [name for name in items if name not in BACKUP_SECTIONS]
        if unknown:
            raise HTTPException(422, f"备份段 {unknown[0]} 无效，可选：{'、'.join(BACKUP_SECTIONS)}")
        return tuple(dict.fromkeys(items))

    @staticmethod
    async def invoke(function, *args, accepted_import: bool = False, **kwargs):
        # 关键字参数原样转给线程，导出时可以指定要打包的段。
        worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        cancelled = None
        try:
            while True:
                try:
                    result = await asyncio.shield(worker)
                    break
                except asyncio.CancelledError as exc:
                    # 线程不会随请求取消；等待真实完成，传输锁不能提前释放。
                    cancelled = exc
                    if worker.done():
                        result = worker.result()
                        break
        except (CreationConflict, AssetInUse) as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(503, "备份读写失败，请检查本机磁盘空间") from exc
        if cancelled is not None and not (
                accepted_import and isinstance(result, (ImportOutcome, BackupImportResult))):
            raise cancelled
        return result

    async def info(self) -> dict:
        caller = self.actor()
        limits = self.service.limits
        sections = dict(SECTION_LABELS)
        if not self.service.gallery_available(caller):
            sections.pop("gallery")
        return {"version": 2, "mode": "append",
                "sections": sections,
                "default_sections": list(DEFAULT_SECTIONS),
                "archive_bytes": limits.archive_bytes, "total_bytes": limits.total_bytes,
                "transfer_archive_bytes": TRANSFER_BACKUP_LIMITS.archive_bytes,
                "document_bytes": limits.document_bytes, "entries": limits.entries,
                "compression_ratio": limits.compression_ratio}

    async def export(self, sections: str | Sequence[str] | None = None) -> Response:
        caller = self.actor()
        selected = self.sections(sections)
        options = {} if selected is None else {"sections": selected}
        if getattr(self.service, "streams_export", False):
            options["stream"] = True
        headers = {
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Content-Disposition": 'attachment; filename="nai-studio-creation.zip"',
        }
        async with self.transfer:
            self.check(caller)
            export_to = getattr(self.service, "export_to", None)
            if not callable(export_to):
                data = await self.invoke(self.service.export, caller, **options)
                self.check(caller)
                return Response(data, media_type="application/zip", headers=headers)
            source = _temporary_file()
            try:
                size = await self.invoke(export_to, caller, source, **options)
                self.check(caller)
                source.seek(0)
                return BackupDownload(source, size, headers)
            except BaseException:
                source.close()
                raise

    async def import_archive(self, request: Request, apply_pending=None) -> dict:
        """读取整包并导入；可选地把待应用设置交给调用方处理。

        apply_pending 由插件层传入，拿到服务返回的导入结果后在当前事件循环里
        应用设置与连接。应用失败只作为提示写进结果，已提交的素材和方案不回滚。
        """
        caller = self.actor()
        async with self.transfer:
            self.check(caller)
            import_file = getattr(self.service, "import_file", None)
            staged = callable(import_file)
            with (_temporary_file() if staged else io.BytesIO()) as raw:
                maximum, received = self.service.limits.archive_bytes, 0
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > maximum:
                        raise HTTPException(413, f"创作备份最多 {maximum // 1048576} MB")
                    if chunk:
                        if staged:
                            await self.invoke(raw.write, chunk)
                        else:
                            raw.write(chunk)
                    del chunk
                self.check(caller)
                if staged:
                    outcome = await self.invoke(import_file, caller, raw, accepted_import=True)
                else:
                    outcome = await self.invoke(self.service.import_archive, caller, raw.getvalue(), accepted_import=True)
            if not isinstance(outcome, (ImportOutcome, BackupImportResult)):
                raise HTTPException(422, "备份导入结果格式无效")
            try:
                self.check(caller)
            except HTTPException as exc:
                # 提交已完成，身份失效只禁止返回详情，不能提示再次导入。
                raise HTTPException(409, {
                    "accepted": True, "status": "committed",
                    "message": "备份已提交到原调用者；当前身份已变化，结果详情不可返回，请勿重复导入",
                }) from exc
        return await self._finish_import(outcome, apply_pending)

    async def _finish_import(self, outcome, apply_pending=None):
        record = outcome.record()
        if apply_pending is not None and isinstance(outcome, BackupImportResult):
            try:
                applied = await apply_pending(outcome)
            except (HTTPException, ValueError) as exc:
                # 数据已经提交，设置没应用只报告提示，不能让调用方以为整个导入失败。
                applied = {"applied": False, "message": str(exc)}
            if applied:
                record["applied"] = dict(applied)
        return record

    async def import_staged(self, source, apply_pending=None, limits=None) -> dict:
        """导入已经落盘且可定位的文件，并沿用相同的身份、归属与导入检查。"""
        caller = self.actor()
        async with self.transfer:
            self.check(caller)
            import_file = getattr(self.service, "import_file", None)
            if not callable(import_file):
                raise HTTPException(500, "当前备份服务不支持分块导入")
            outcome = await self.invoke(
                import_file, caller, source, accepted_import=True, limits=limits
            )
            if not isinstance(outcome, (ImportOutcome, BackupImportResult)):
                raise HTTPException(422, "备份导入结果格式无效")
            try:
                self.check(caller)
            except HTTPException as exc:
                raise HTTPException(409, {
                    "accepted": True, "status": "committed",
                    "message": "备份已提交到原调用者；当前身份已变化，结果详情不可返回，请勿重复导入",
                }) from exc
        return await self._finish_import(outcome, apply_pending)
