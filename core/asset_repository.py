"""素材记录、关联和编码缓存共用现有事务连接，不复制业务数据库。"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import asdict, replace

from .assets import (
    AssetInUse,
    AssetUse,
    CreationConflict,
    ImageAsset,
    valid_identity,
    valid_owner,
    valid_revision,
    valid_timestamp,
)
from .vibe_cache import ENCODING_TEXT_LIMIT, VibeCacheKey


def initialize_asset_schema(db):
    statements = (
        "CREATE TABLE IF NOT EXISTS image_assets (owner TEXT NOT NULL, id TEXT NOT NULL, "
        "name_folded TEXT NOT NULL, image_reference TEXT NOT NULL, data TEXT NOT NULL, "
        "revision INTEGER NOT NULL, PRIMARY KEY(owner, id), UNIQUE(owner, name_folded))",
        "CREATE INDEX IF NOT EXISTS asset_images ON image_assets(image_reference)",
        "CREATE TABLE IF NOT EXISTS asset_links (owner TEXT NOT NULL, asset_id TEXT NOT NULL, "
        "kind TEXT NOT NULL, source_id TEXT NOT NULL, PRIMARY KEY(owner, asset_id, kind, source_id))",
        "CREATE INDEX IF NOT EXISTS asset_sources ON asset_links(owner, kind, source_id)",
        "CREATE TABLE IF NOT EXISTS vibe_encodings (id TEXT PRIMARY KEY, owner TEXT NOT NULL, "
        "encoding TEXT NOT NULL, bytes INTEGER NOT NULL, accessed REAL NOT NULL)",
    )
    for statement in statements:
        db.execute(statement)


# 先按路径和类型取值，再遍历数组；不依赖 SQLite 格式化 json_tree 路径的方式。
_TASK_REF_TEXT = ("reference", "request.reference", "vibe",
                  "source_images.image", "source_images.parameters", "source_images.vibe")
_TASK_REF_ARRAYS = ("vibe", "director", "source_images.vibe", "source_images.director")


def _task_reference_values(payload):
    fields = [
        f"CASE json_type({payload},'$.{key}') WHEN '{kind}' THEN json_extract({payload},'$.{key}') END"
        for kind, keys in (("text", _TASK_REF_TEXT), ("array", _TASK_REF_ARRAYS)) for key in keys
    ]
    return f"CASE WHEN json_valid({payload}) THEN json_array({','.join(fields)}) ELSE '[]' END"


def _task_reference_rows(payload):
    return f"json_tree({_task_reference_values(payload)}) AS picture"


_TASK_PICTURES = "picture.type='text' AND picture.path IN (" + ",".join(
    ["'$'", *(f"'$[{index}]'" for index in range(
        len(_TASK_REF_TEXT), len(_TASK_REF_TEXT) + len(_TASK_REF_ARRAYS)
    ))]
) + ")"


def require_task_asset_schema(db):
    """已有任务缺少引用索引时拒绝启动，不转换旧数据。"""
    names = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE "
        "(type='table' AND name IN ('tasks','task_asset_refs')) OR "
        "(type='trigger' AND name IN ('task_refs_insert','task_refs_update','task_refs_delete'))"
    )}
    if ("tasks" in names and len(names) != 5
            and db.execute("SELECT 1 FROM tasks LIMIT 1").fetchone() is not None):
        raise ValueError("已有任务缺少当前素材引用索引；请在未装过插件的环境全新安装，旧数据没有转换")


def initialize_task_asset_refs(db):
    """事务触发器覆盖新任务保存、恢复、清理和替换。"""
    db.execute(
        "CREATE TABLE IF NOT EXISTS task_asset_refs (task_id TEXT NOT NULL, reference TEXT NOT NULL, "
        "PRIMARY KEY(task_id,reference))"
    )
    db.execute("CREATE INDEX IF NOT EXISTS task_asset_ref_lookup ON task_asset_refs(reference,task_id)")
    sync_new = (
        "INSERT OR IGNORE INTO task_asset_refs(task_id,reference) "
        f"SELECT DISTINCT NEW.id,picture.atom FROM {_task_reference_rows('NEW.data')} WHERE "
        + _TASK_PICTURES + "; "
    )
    changed = f"{_task_reference_values('OLD.data')} IS NOT {_task_reference_values('NEW.data')}"
    db.execute(
        "CREATE TRIGGER IF NOT EXISTS task_refs_insert AFTER INSERT ON tasks BEGIN "
        "DELETE FROM task_asset_refs WHERE task_id=NEW.id; " + sync_new + " END"
    )
    db.execute(
        "CREATE TRIGGER IF NOT EXISTS task_refs_update AFTER UPDATE OF data,id ON tasks "
        "WHEN OLD.id IS NOT NEW.id OR " + changed + " BEGIN "
        "DELETE FROM task_asset_refs WHERE task_id IN (OLD.id,NEW.id); " + sync_new + " END"
    )
    db.execute(
        "CREATE TRIGGER IF NOT EXISTS task_refs_delete AFTER DELETE ON tasks BEGIN "
        "DELETE FROM task_asset_refs WHERE task_id=OLD.id; END"
    )


class AssetRepository:
    def __init__(self, connect: Callable, *, clock: Callable[[], float] = time.time,
                 max_cache_entries: int = 256, max_cache_bytes: int = 64 * 1024 * 1024):
        if any(type(value) is not int or value < 1 for value in (max_cache_entries, max_cache_bytes)):
            raise ValueError("编码缓存容量应为正整数")
        self.connect = connect
        self.clock = clock
        self.max_cache_entries = max_cache_entries
        self.max_cache_bytes = max_cache_bytes
        with self.connect() as db:
            initialize_asset_schema(db)

    def _now(self):
        return valid_timestamp(self.clock())

    @staticmethod
    def _asset(row, owner, identity):
        if row is None:
            return None
        try:
            asset = ImageAsset(**json.loads(row[0]))
        except (TypeError, ValueError) as exc:
            raise ValueError("素材记录已损坏") from exc
        if asset.owner != owner or asset.id != identity or asset.revision != row[1]:
            raise ValueError("素材记录归属或版本已损坏")
        return asset

    def get_asset(self, owner: str, identity: str) -> ImageAsset | None:
        valid_owner(owner)
        valid_identity(identity)
        with self.connect() as db:
            row = db.execute("SELECT data, revision FROM image_assets WHERE owner=? AND id=?", (owner, identity)).fetchone()
        return self._asset(row, owner, identity)

    def list_assets(self, owner: str, *, query: str = "", offset: int = 0, limit: int = 40) -> list[ImageAsset]:
        valid_owner(owner)
        if not isinstance(query, str) or len(query) > 200:
            raise ValueError("素材搜索最多 200 字符")
        if type(offset) is not int or not 0 <= offset <= 200000 or type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("素材分页无效")
        with self.connect() as db:
            rows = db.execute(
                "SELECT data, revision, id FROM image_assets WHERE owner=? AND instr(name_folded, ?)>0 "
                "ORDER BY name_folded, id LIMIT ? OFFSET ?", (owner, query.casefold(), limit, offset)
            ).fetchall()
        return [self._asset(row, owner, row[2]) for row in rows]

    def resolve_asset(self, owner: str, selector: str) -> ImageAsset | None:
        valid_owner(owner)
        if not isinstance(selector, str) or not selector.strip() or len(selector.strip()) > 120:
            raise ValueError("素材编号或名称应为 1-120 字符")
        selector = selector.strip()
        with self.connect() as db:
            row = db.execute("SELECT data,revision,id FROM image_assets WHERE owner=? AND id=?",
                             (owner, selector)).fetchone()
            if row is None:
                row = db.execute("SELECT data,revision,id FROM image_assets WHERE owner=? AND name_folded=?",
                                 (owner, selector.casefold())).fetchone()
        return self._asset(row, owner, row[2]) if row is not None else None

    def page_assets(self, owner: str, *, query: str = "", offset: int = 0, limit: int = 40) -> dict:
        valid_owner(owner)
        if not isinstance(query, str) or len(query) > 200:
            raise ValueError("素材搜索最多 200 字符")
        if type(offset) is not int or not 0 <= offset <= 200000 or type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("素材分页无效")
        with self.connect() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT count(*) FROM image_assets WHERE owner=? AND instr(name_folded,?)>0",
                               (owner, query.casefold())).fetchone()[0]
            rows = db.execute("SELECT data,revision,id FROM image_assets WHERE owner=? AND instr(name_folded,?)>0 "
                              "ORDER BY name_folded,id LIMIT ? OFFSET ?", (owner, query.casefold(), limit, offset)).fetchall()
        return {"items": [self._asset(row, owner, row[2]) for row in rows], "total": total,
                "offset": offset, "limit": limit, "has_more": offset + len(rows) < total}

    def save_asset(self, asset: ImageAsset, *, expected_revision: int,
                   persist_image: Callable[[sqlite3.Connection], None] | None = None) -> ImageAsset:
        if not isinstance(asset, ImageAsset):
            raise ValueError("素材记录无效")
        valid_revision(expected_revision)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT data, revision FROM image_assets WHERE owner=? AND id=?", (asset.owner, asset.id)).fetchone()
            previous = self._asset(row, asset.owner, asset.id)
            if (previous.revision if previous else 0) != expected_revision:
                raise CreationConflict("素材已更新，请重新加载后保存")
            if previous and previous.image_reference != asset.image_reference and self._uses(db, previous):
                raise AssetInUse("素材仍被方案或任务使用，不能直接更换图片")
            duplicate = db.execute("SELECT id FROM image_assets WHERE owner=? AND name_folded=? AND id<>?",
                                   (asset.owner, asset.name.casefold(), asset.id)).fetchone()
            if duplicate is not None:
                raise ValueError("当前用户已有同名素材")
            now = self._now()
            stored = replace(asset, revision=expected_revision + 1,
                             created_at=previous.created_at if previous else now,
                             updated_at=now)
            if persist_image is not None:
                persist_image(db)
            try:
                db.execute(
                    "INSERT INTO image_assets(owner,id,name_folded,image_reference,data,revision) VALUES(?,?,?,?,?,?) "
                    "ON CONFLICT(owner,id) DO UPDATE SET name_folded=excluded.name_folded, "
                    "image_reference=excluded.image_reference,data=excluded.data,revision=excluded.revision",
                    (stored.owner, stored.id, stored.name.casefold(), stored.image_reference,
                     json.dumps(asdict(stored), ensure_ascii=False), stored.revision),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("当前用户已有同名素材") from exc
            return stored

    @staticmethod
    def _uses(db, asset):
        uses = {AssetUse(kind, identity) for kind, identity in db.execute(
            "SELECT kind,source_id FROM asset_links WHERE owner=? AND asset_id=?", (asset.owner, asset.id))}
        indexed = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_asset_refs'"
        ).fetchone()
        if indexed:
            rows = db.execute(
                "SELECT t.id FROM task_asset_refs AS r CROSS JOIN tasks AS t ON t.id=r.task_id "
                "WHERE r.reference=? AND t.owner=?", (asset.image_reference, asset.owner)
            )
        else:
            # 独立素材存储可共用尚未建立索引的任务表，仍保护旧引用。
            rows = db.execute(
                f"SELECT DISTINCT t.id FROM tasks AS t,{_task_reference_rows('t.data')} "
                "WHERE t.owner=? AND picture.atom=? AND " + _TASK_PICTURES,
                (asset.owner, asset.image_reference),
            )
        uses.update(AssetUse("task", identity) for (identity,) in rows)
        return tuple(sorted(uses, key=lambda use: (use.kind, use.source_id)))

    def asset_uses(self, owner: str, identity: str) -> tuple[AssetUse, ...]:
        valid_owner(owner)
        valid_identity(identity)
        with self.connect() as db:
            asset = self._asset(db.execute("SELECT data,revision FROM image_assets WHERE owner=? AND id=?",
                                          (owner, identity)).fetchone(), owner, identity)
            if asset is None:
                raise ValueError("素材不存在或不属于当前用户")
            return self._uses(db, asset)

    def replace_links(self, owner: str, kind: str, source_id: str, asset_ids) -> None:
        valid_owner(owner)
        AssetUse(kind, source_id)
        if not isinstance(asset_ids, (tuple, list)) or len(asset_ids) > 32:
            raise ValueError("一次关联最多 32 个素材")
        identities = tuple(dict.fromkeys(valid_identity(identity) for identity in asset_ids))
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for identity in identities:
                if db.execute("SELECT 1 FROM image_assets WHERE owner=? AND id=?", (owner, identity)).fetchone() is None:
                    raise ValueError("素材不存在或不属于当前用户")
            db.execute("DELETE FROM asset_links WHERE owner=? AND kind=? AND source_id=?", (owner, kind, source_id))
            db.executemany("INSERT INTO asset_links(owner,asset_id,kind,source_id) VALUES(?,?,?,?)",
                           ((owner, identity, kind, source_id) for identity in identities))

    def delete_asset(self, owner: str, identity: str, *, expected_revision: int) -> bool:
        valid_owner(owner)
        valid_identity(identity)
        valid_revision(expected_revision)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            asset = self._asset(db.execute("SELECT data,revision FROM image_assets WHERE owner=? AND id=?",
                                          (owner, identity)).fetchone(), owner, identity)
            if asset is None:
                return False
            if asset.revision != expected_revision:
                raise CreationConflict("素材已更新，请重新加载后删除")
            if self._uses(db, asset):
                raise AssetInUse("素材仍被方案或任务使用，不能直接删除")
            db.execute("DELETE FROM image_assets WHERE owner=? AND id=?", (owner, identity))
            return True

    def get_encoding(self, key: VibeCacheKey) -> str | None:
        if not isinstance(key, VibeCacheKey):
            raise ValueError("编码缓存键无效")
        with self.connect() as db:
            row = db.execute("SELECT encoding FROM vibe_encodings WHERE id=? AND owner=?", (key.fingerprint, key.owner)).fetchone()
            if row is None:
                return None
            encoding = row[0]
            if not isinstance(encoding, str) or not encoding.strip() or len(encoding.encode("utf-8")) > ENCODING_TEXT_LIMIT:
                db.execute("DELETE FROM vibe_encodings WHERE id=? AND owner=?", (key.fingerprint, key.owner))
                return None
            db.execute("UPDATE vibe_encodings SET accessed=? WHERE id=? AND owner=?", (self._now(), key.fingerprint, key.owner))
            return encoding

    def put_encoding(self, key: VibeCacheKey, encoding: str) -> None:
        if not isinstance(key, VibeCacheKey) or not isinstance(encoding, str) or not encoding.strip():
            raise ValueError("编码缓存记录无效")
        size = len(encoding.encode("utf-8"))
        if size > min(ENCODING_TEXT_LIMIT, self.max_cache_bytes):
            raise ValueError("编码结果超过缓存大小限制")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO vibe_encodings(id,owner,encoding,bytes,accessed) VALUES(?,?,?,?,?) "
                       "ON CONFLICT(id) DO UPDATE SET encoding=excluded.encoding,bytes=excluded.bytes,accessed=excluded.accessed",
                       (key.fingerprint, key.owner, encoding, size, self._now()))
            count, total = db.execute("SELECT count(*),coalesce(sum(bytes),0) FROM vibe_encodings").fetchone()
            for identity, length in db.execute("SELECT id,bytes FROM vibe_encodings ORDER BY accessed,rowid").fetchall():
                if count <= self.max_cache_entries and total <= self.max_cache_bytes:
                    break
                db.execute("DELETE FROM vibe_encodings WHERE id=?", (identity,))
                count -= 1
                total -= length
