"""Persistent disk-backed upload and export sessions for large transfers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

DEFAULT_TTL = 7 * 24 * 60 * 60
DEFAULT_CHUNK_SIZE = 2 * 1024 * 1024
MIN_CHUNK_SIZE = 64 * 1024
MAX_CHUNK_SIZE = 8 * 1024 * 1024
MAX_CHUNKS = 100000
COPY_BUFFER = 256 * 1024
ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def _now():
    return time.time()


def _atomic_json(path: Path, value: dict):
    """Write JSON beside the target and replace it, so readers see one version."""
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    try:
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except OSError:
            pass


def _read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _safe_filename(value, fallback: str) -> str:
    name = str(value or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if ch >= " " and ch not in '<>:"|?*').strip().strip(".")
    return (name or fallback)[:180]


def _validate_id(value) -> str:
    identity = str(value or "")
    if not ID_PATTERN.fullmatch(identity):
        raise KeyError("传输会话不存在")
    return identity


def _json_safe_options(options, limit=128 * 1024):
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("传输选项格式无效")
    encoded = json.dumps(options, ensure_ascii=False)
    if len(encoded.encode("utf-8")) > limit:
        raise ValueError("传输选项过大")
    return json.loads(encoded)


class TransferStore:
    """Owns metadata and files below the plugin data directory.

    All methods are synchronous and cheap; the HTTP layer calls them from a
    worker thread. Only small metadata values stay in memory.
    """

    def __init__(self, root, ttl: int = DEFAULT_TTL):
        self.root = Path(root) / "transfers"
        self.uploads_dir = self.root / "uploads"
        self.exports_dir = self.root / "exports"
        self.ttl = int(ttl)
        self._init_lock = threading.Lock()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._recover()

    def _recover(self):
        with self._init_lock:
            for folder in (self.uploads_dir, self.exports_dir):
                for session in folder.iterdir():
                    if not session.is_dir():
                        continue
                    meta_path = session / "meta.json"
                    meta = _read_json(meta_path)
                    if meta is None:
                        continue
                    changed = False
                    if meta.get("state") == "committing":
                        meta["state"] = "failed"
                        meta["error"] = "上次提交在完成前中断，请确认导入结果后重新上传，避免重复导入"
                        meta["updated_at"] = _now()
                        changed = True
                    elif meta.get("state") in {"running", "queued"} and folder == self.exports_dir:
                        meta["state"] = "queued"
                        meta["error"] = None
                        changed = True
                    if changed:
                        _atomic_json(meta_path, meta)

    def cleanup(self):
        """Delete expired sessions and stale temporary chunk files."""
        now = _now()
        removed = 0
        for folder in (self.uploads_dir, self.exports_dir):
            for session in list(folder.iterdir()):
                if not session.is_dir():
                    continue
                meta = _read_json(session / "meta.json")
                if meta is None:
                    try:
                        if now - session.stat().st_mtime > 3600:
                            shutil.rmtree(session, ignore_errors=True)
                            removed += 1
                    except OSError:
                        pass
                    continue
                if float(meta.get("expires_at", 0)) < now:
                    shutil.rmtree(session, ignore_errors=True)
                    removed += 1
                    continue
                tmp = session / "tmp"
                if tmp.is_dir():
                    cutoff = now - 3600
                    for part in tmp.glob("*.part"):
                        try:
                            if part.stat().st_mtime < cutoff:
                                part.unlink()
                        except OSError:
                            pass
        return removed

    # ---- uploads -----------------------------------------------------

    def _upload_dir(self, identity):
        return self.uploads_dir / _validate_id(identity)

    def _upload_meta_path(self, identity):
        return self._upload_dir(identity) / "meta.json"

    def upload_meta(self, identity):
        meta = _read_json(self._upload_meta_path(identity))
        if meta is None:
            raise KeyError("上传会话不存在或已过期")
        return meta

    def upload_status(self, meta):
        chunk_size = int(meta["chunk_size"])
        size = int(meta["size"])
        chunks = int(meta["chunks"])
        completed = sorted(int(item) for item in meta.get("completed", ()))
        uploaded = sum(
            min(chunk_size, size - index * chunk_size)
            for index in completed
            if 0 <= index < chunks
        )
        missing = None
        present = set(completed)
        for index in range(chunks):
            if index not in present:
                missing = index
                break
        return {
            "id": meta["id"],
            "kind": meta["kind"],
            "filename": meta.get("filename", ""),
            "size": size,
            "chunk_size": chunk_size,
            "chunks": chunks,
            "completed": completed,
            "uploaded_bytes": uploaded,
            "next": missing,
            "state": meta.get("state", "uploading"),
            "sha256": meta.get("sha256") or "",
            "result": meta.get("result"),
            "error": meta.get("error"),
            "created_at": meta.get("created_at", 0),
            "updated_at": meta.get("updated_at", 0),
            "expires_at": meta.get("expires_at", 0),
        }

    def create_upload(self, owner, kind, filename, size, *, chunk_size=None,
                      sha256=None, options=None, max_size=None):
        if not isinstance(owner, str) or not owner:
            raise ValueError("传输调用者无效")
        kind = str(kind or "").strip()
        if not kind or len(kind) > 48 or not re.fullmatch(r"[a-z0-9_-]+", kind):
            raise ValueError("传输类型无效")
        try:
            size = int(size)
        except (TypeError, ValueError) as exc:
            raise ValueError("文件大小无效") from exc
        if size <= 0:
            raise ValueError("不能上传空文件")
        if max_size is not None and size > int(max_size):
            raise ValueError("文件超过该类型允许的大小")
        if size > 8 * 1024 * 1024 * 1024:
            raise ValueError("单文件最多 8 GB")
        if chunk_size is None:
            chunk_size = DEFAULT_CHUNK_SIZE
        try:
            chunk_size = int(chunk_size)
        except (TypeError, ValueError) as exc:
            raise ValueError("分块大小无效") from exc
        if chunk_size < MIN_CHUNK_SIZE or chunk_size > MAX_CHUNK_SIZE:
            raise ValueError(
                f"分块大小需在 {MIN_CHUNK_SIZE // 1024} KB 到 {MAX_CHUNK_SIZE // 1024 // 1024} MB 之间"
            )
        chunks = (size + chunk_size - 1) // chunk_size
        if chunks > MAX_CHUNKS:
            raise ValueError("分块数量过多，请增大分块")
        digest = None
        if sha256:
            digest = str(sha256).strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("文件摘要格式无效")
        now = _now()
        identity = uuid.uuid4().hex
        folder = self.uploads_dir / identity
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "tmp").mkdir()
        try:
            with open(folder / "data.bin", "wb"):
                pass
            meta = {
                "id": identity,
                "owner": owner,
                "kind": kind,
                "filename": _safe_filename(filename, "upload.bin"),
                "size": size,
                "chunk_size": chunk_size,
                "chunks": chunks,
                "completed": [],
                "state": "uploading",
                "sha256": digest,
                "options": _json_safe_options(options),
                "result": None,
                "error": None,
                "created_at": now,
                "updated_at": now,
                "expires_at": now + self.ttl,
            }
            _atomic_json(folder / "meta.json", meta)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return self.upload_status(meta)

    def upload_chunk_temp(self, identity, index, suffix=".part") -> Path:
        folder = self._upload_dir(identity)
        tmp = folder / "tmp"
        tmp.mkdir(exist_ok=True)
        return tmp / f"chunk-{int(index)}-{uuid.uuid4().hex}{suffix}"

    @staticmethod
    def expected_chunk_size(meta, index):
        index = int(index)
        chunks = int(meta["chunks"])
        if index < 0 or index >= chunks:
            raise IndexError("分块编号超出范围")
        chunk_size = int(meta["chunk_size"])
        return min(chunk_size, int(meta["size"]) - index * chunk_size)

    def merge_chunk(self, identity, index, temp_path, *, chunk_sha256=None):
        """Merge a fully received temporary chunk into its offset, idempotently."""
        index = int(index)
        folder = self._upload_dir(identity)
        meta = self.upload_meta(identity)
        state = meta.get("state")
        if state == "committed":
            return self.upload_status(meta)
        if state not in {"uploading", "ready"}:
            raise ValueError("上传正在提交或已失败")
        expected = self.expected_chunk_size(meta, index)
        temp_path = Path(temp_path)
        try:
            actual = temp_path.stat().st_size
            if actual != expected:
                raise ValueError("分块大小与声明不一致")
            if chunk_sha256:
                supplied = str(chunk_sha256).strip().lower()
                if not re.fullmatch(r"[0-9a-f]{64}", supplied):
                    raise ValueError("分块摘要格式无效")
                digest = hashlib.sha256()
                with open(temp_path, "rb") as handle:
                    while True:
                        block = handle.read(COPY_BUFFER)
                        if not block:
                            break
                        digest.update(block)
                if digest.hexdigest() != supplied:
                    raise ValueError("分块摘要校验失败")
            completed = [int(item) for item in meta.get("completed", ())]
            if index in completed:
                return self.upload_status(meta)
            data_path = folder / "data.bin"
            mode = "r+b" if data_path.exists() else "w+b"
            with open(temp_path, "rb") as source, open(data_path, mode) as target:
                target.seek(index * int(meta["chunk_size"]))
                while True:
                    block = source.read(COPY_BUFFER)
                    if not block:
                        break
                    target.write(block)
                target.flush()
                os.fsync(target.fileno())
            completed.append(index)
            completed.sort()
            meta["completed"] = completed
            meta["updated_at"] = _now()
            meta["expires_at"] = meta["updated_at"] + self.ttl
            if len(completed) == int(meta["chunks"]):
                meta["state"] = "ready"
            _atomic_json(folder / "meta.json", meta)
            return self.upload_status(meta)
        finally:
            try:
                temp_path.unlink()
            except OSError:
                pass

    def upload_file(self, identity) -> Path:
        path = self._upload_dir(identity) / "data.bin"
        if not path.is_file():
            raise KeyError("上传数据不存在")
        return path

    def mark_upload_committing(self, identity):
        folder = self._upload_dir(identity)
        meta = self.upload_meta(identity)
        meta["state"] = "committing"
        meta["error"] = None
        meta["updated_at"] = _now()
        _atomic_json(folder / "meta.json", meta)
        return meta

    def mark_upload_committed(self, identity, result):
        folder = self._upload_dir(identity)
        meta = self.upload_meta(identity)
        meta["state"] = "committed"
        meta["result"] = result
        meta["error"] = None
        meta["updated_at"] = _now()
        meta["expires_at"] = meta["updated_at"] + self.ttl
        _atomic_json(folder / "meta.json", meta)
        try:
            (folder / "data.bin").unlink()
        except OSError:
            pass
        return self.upload_status(meta)

    def mark_upload_failed(self, identity, message):
        folder = self._upload_dir(identity)
        meta = self.upload_meta(identity)
        meta["state"] = "failed"
        meta["error"] = str(message)[:2000]
        meta["updated_at"] = _now()
        _atomic_json(folder / "meta.json", meta)
        return self.upload_status(meta)

    def delete_upload(self, identity):
        folder = self._upload_dir(identity)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)

    def list_uploads(self, owner, kind=None):
        items = []
        for folder in self.uploads_dir.iterdir():
            if not folder.is_dir():
                continue
            meta = _read_json(folder / "meta.json")
            if meta is None or meta.get("owner") != owner:
                continue
            if kind and meta.get("kind") != kind:
                continue
            items.append(self.upload_status(meta))
        items.sort(key=lambda item: item.get("updated_at", 0), reverse=True)
        return items

    # ---- exports -----------------------------------------------------

    def _export_dir(self, identity):
        return self.exports_dir / _validate_id(identity)

    def _export_meta_path(self, identity):
        return self._export_dir(identity) / "meta.json"

    def export_meta(self, identity):
        meta = _read_json(self._export_meta_path(identity))
        if meta is None:
            raise KeyError("导出任务不存在或已过期")
        return meta

    def export_status(self, meta):
        folder = self.exports_dir / meta["id"]
        built = 0
        if meta.get("state") in {"queued", "running"}:
            for name in ("artifact.part",):
                try:
                    built = (folder / name).stat().st_size
                except OSError:
                    pass
        return {
            "id": meta["id"],
            "kind": meta["kind"],
            "filename": meta.get("filename", ""),
            "state": meta.get("state", "queued"),
            "size": int(meta.get("size", 0)),
            "built_bytes": built,
            "sha256": meta.get("sha256") or "",
            "etag": meta.get("etag") or "",
            "result": meta.get("result"),
            "error": meta.get("error"),
            "created_at": meta.get("created_at", 0),
            "updated_at": meta.get("updated_at", 0),
            "expires_at": meta.get("expires_at", 0),
        }

    def create_export(self, owner, kind, filename, options=None):
        if not isinstance(owner, str) or not owner:
            raise ValueError("传输调用者无效")
        kind = str(kind or "").strip()
        if not kind or len(kind) > 48 or not re.fullmatch(r"[a-z0-9_-]+", kind):
            raise ValueError("导出类型无效")
        now = _now()
        identity = uuid.uuid4().hex
        folder = self.exports_dir / identity
        folder.mkdir(parents=True, exist_ok=False)
        try:
            meta = {
                "id": identity,
                "owner": owner,
                "kind": kind,
                "filename": _safe_filename(filename, "export.bin"),
                "options": _json_safe_options(options),
                "state": "queued",
                "size": 0,
                "sha256": "",
                "etag": "",
                "result": None,
                "error": None,
                "created_at": now,
                "updated_at": now,
                "expires_at": now + self.ttl,
            }
            _atomic_json(folder / "meta.json", meta)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return self.export_status(meta)

    def export_build_path(self, identity):
        folder = self._export_dir(identity)
        return folder / "artifact.part"

    def export_artifact_path(self, identity):
        folder = self._export_dir(identity)
        return folder / "artifact.bin"

    def mark_export_running(self, identity):
        folder = self._export_dir(identity)
        meta = self.export_meta(identity)
        meta["state"] = "running"
        meta["error"] = None
        meta["updated_at"] = _now()
        _atomic_json(folder / "meta.json", meta)
        return meta

    def mark_export_completed(self, identity, size, sha256, etag, result=None):
        folder = self._export_dir(identity)
        part = folder / "artifact.part"
        final = folder / "artifact.bin"
        if part.exists():
            os.replace(part, final)
        meta = self.export_meta(identity)
        meta["state"] = "completed"
        meta["size"] = int(size)
        meta["sha256"] = sha256
        meta["etag"] = etag
        meta["result"] = result
        meta["error"] = None
        meta["updated_at"] = _now()
        meta["expires_at"] = meta["updated_at"] + self.ttl
        _atomic_json(folder / "meta.json", meta)
        return self.export_status(meta)

    def mark_export_failed(self, identity, message):
        folder = self._export_dir(identity)
        meta = self.export_meta(identity)
        meta["state"] = "failed"
        meta["error"] = str(message)[:2000]
        meta["updated_at"] = _now()
        _atomic_json(folder / "meta.json", meta)
        return self.export_status(meta)

    def reset_export_for_retry(self, identity):
        folder = self._export_dir(identity)
        meta = self.export_meta(identity)
        meta["state"] = "queued"
        meta["error"] = None
        meta["updated_at"] = _now()
        _atomic_json(folder / "meta.json", meta)
        try:
            (folder / "artifact.part").unlink()
        except OSError:
            pass
        return meta

    def delete_export(self, identity):
        folder = self._export_dir(identity)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)

    def list_exports(self, owner, kind=None):
        items = []
        for folder in self.exports_dir.iterdir():
            if not folder.is_dir():
                continue
            meta = _read_json(folder / "meta.json")
            if meta is None or meta.get("owner") != owner:
                continue
            if kind and meta.get("kind") != kind:
                continue
            items.append(self.export_status(meta))
        items.sort(key=lambda item: item.get("updated_at", 0), reverse=True)
        return items
