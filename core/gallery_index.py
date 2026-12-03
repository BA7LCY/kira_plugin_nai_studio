"""可选的图库 SQLite 索引：只做候选预筛，最终判定仍交给 GalleryQuery。

索引保存每个任务参与关键词搜索的完整文字（与 gallery_query.search_text 同源），
用普通表加一层 FTS5 trigram 虚拟表加速。两种查询得到的候选都只是“可能命中”的
超集：FTS 的 trigram 子串匹配和普通表的 instr 子串匹配都比 search.matches 的
词边界规则宽松，所以 repository 仍要用 GalleryQuery.accepts 精确判定。

索引可能不存在、没建完或损坏。这里所有公开函数都只记日志并返回保守结果，
绝不让图库搜索或任务保存失败；调用方拿到 None/False 时应退回原来的全表扫描。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Iterable

LOGGER = logging.getLogger(__name__)

# 索引结构版本。结构变化时提升它，ensure() 会清空并重新回填。
SCHEMA_VERSION = 2
# 索引里的文字和最终判定共用同一份拼接规则，见 gallery_query.search_text。
# 普通表与 FTS 表按 rid 对齐；FTS 只是普通表之上的一层加速。
#   gallery_index_meta:  单行元数据（版本、是否回填完成、是否启用 FTS）
#   gallery_index_rows:  rid 主键、任务编号唯一、完整可搜索文字
#   gallery_index_fts:   fts5(body, tokenize='trigram')，rowid 对应 rows.rid
# FTS5 trigram 只能匹配 3 个字符以上的子串，短词会改走普通表的 instr。
TRIGRAM_MINIMUM = 3
# 候选超过这个数量就放弃索引加速、退回全表扫描：既避免把巨大的 IN 参数
# 塞给老版本 SQLite（默认上限 999 个变量），也避免一次搜索占用太多内存。
CANDIDATE_LIMIT = 900


def ensure(conn) -> bool:
    """建好索引表并确认可用；失败只记日志，返回 False 让调用方走旧路径。

    FTS 虚拟表按需建立：只有真的要写入索引正文时才会创建它，空库不会留下
    FTS 的影子表，备份等只读功能枚举表结构时也不会被拖累。
    """
    try:
        _create_tables(conn)
        row = conn.execute("SELECT version, fts FROM gallery_index_meta WHERE id = 1").fetchone()
        if row is None:
            fts = 1 if fts_available(conn) else 0
            conn.execute(
                "INSERT INTO gallery_index_meta (id, version, ready, fts, updated) "
                "VALUES (1, ?, 0, ?, ?)",
                (SCHEMA_VERSION, fts, time.time()),
            )
            return True
        version, fts = int(row[0]), bool(row[1])
        if version != SCHEMA_VERSION:
            fts = _reset(conn) and fts_available(conn)
            conn.execute(
                "UPDATE gallery_index_meta SET version = ?, ready = 0, fts = ?, updated = ? "
                "WHERE id = 1",
                (SCHEMA_VERSION, int(fts), time.time()),
            )
        elif fts and _table_exists(conn, "gallery_index_fts"):
            # 已经建好的 FTS 表损坏时永久降级；表还没建是正常状态。
            _validate_fts(conn)
        # 普通表损坏时整个索引不可用；让 repository 直接走全表扫描。
        conn.execute("SELECT rid FROM gallery_index_rows LIMIT 1").fetchone()
        return True
    except Exception as error:
        LOGGER.warning("图库索引不可用，搜索将退回全表扫描：%s", error)
        return False


def rebuild(conn, rows: Iterable[tuple[str, str]]) -> bool:
    """用 (任务编号, 可搜索文字) 重建整个索引；失败只记日志。"""
    entries = [(str(identity), str(text)) for identity, text in rows]
    try:
        _create_tables(conn)
        meta = conn.execute("SELECT fts FROM gallery_index_meta WHERE id = 1").fetchone()
        fts = _reset(conn) and fts_available(conn)
        if meta is None:
            conn.execute(
                "INSERT INTO gallery_index_meta (id, version, ready, fts, updated) "
                "VALUES (1, ?, 0, ?, ?)",
                (SCHEMA_VERSION, int(fts), time.time()),
            )
        else:
            conn.execute(
                "UPDATE gallery_index_meta SET version = ?, ready = 0, fts = ?, updated = ? "
                "WHERE id = 1",
                (SCHEMA_VERSION, int(fts), time.time()),
            )
        if entries and not remember_many(conn, entries):
            return False
        return mark_ready(conn)
    except Exception as error:
        return _fail(conn, error)


def remember(conn, identity, text) -> bool:
    """写入或更新一个任务的索引文字。"""
    return remember_many(conn, [(identity, text)])


def remember_many(conn, rows: Iterable[tuple[str, str] | tuple[str, str, str]]) -> bool:
    """同时保存候选正文和精确展示正文；旧的两列调用不参与精确快查。"""
    entries = [(str(row[0]), str(row[1]), str(row[2]) if len(row) == 3 else None) for row in rows]
    if not entries:
        return True
    try:
        meta = _meta(conn)
        if meta is None:
            return False
        fts = meta["fts"] and _ensure_fts(conn)
        if meta["fts"] and not fts:
            # 建 FTS 表失败说明这台机器上用不了它；普通表仍完整，继续服务。
            conn.execute(
                "UPDATE gallery_index_meta SET fts = 0, updated = ? WHERE id = 1", (time.time(),)
            )
        conn.executemany(
            "INSERT INTO gallery_index_rows (id, body, display) VALUES (?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET body=excluded.body, display=excluded.display",
            entries,
        )
        if fts:
            # json_each 只占一个 SQL 变量，避免批量编号触发 SQLite 的变量上限。
            wanted = json.dumps([identity for identity, _, _ in entries], ensure_ascii=False)
            bodies = {identity: text for identity, text, _ in entries}
            mapping = conn.execute(
                "SELECT id, rid FROM gallery_index_rows "
                "WHERE id IN (SELECT value FROM json_each(?))",
                (wanted,),
            ).fetchall()
            conn.executemany(
                "INSERT OR REPLACE INTO gallery_index_fts (rowid, body) VALUES (?, ?)",
                [(rid, bodies[identity]) for identity, rid in mapping],
            )
        return True
    except Exception as error:
        return _fail(conn, error)


def forget(conn, identities: Iterable[str]) -> bool:
    """删除任务对应的索引行；任务已经先删掉时也不报错。"""
    values = [str(identity) for identity in identities if identity]
    if not values:
        return True
    try:
        meta = _meta(conn)
        if meta is None:
            return False
        wanted = json.dumps(values, ensure_ascii=False)
        if meta["fts"] and _table_exists(conn, "gallery_index_fts"):
            rids = conn.execute(
                "SELECT rid FROM gallery_index_rows WHERE id IN (SELECT value FROM json_each(?))",
                (wanted,),
            ).fetchall()
            if rids:
                conn.executemany("DELETE FROM gallery_index_fts WHERE rowid = ?", rids)
        conn.execute(
            "DELETE FROM gallery_index_rows WHERE id IN (SELECT value FROM json_each(?))",
            (wanted,),
        )
        return True
    except Exception as error:
        return _fail(conn, error)


def prune(conn) -> bool:
    """清理指向已不存在任务的孤儿索引行，避免索引表无限长大。"""
    try:
        meta = _meta(conn)
        if meta is None:
            return False
        orphan_rids = conn.execute(
            "SELECT rid FROM gallery_index_rows AS r WHERE NOT EXISTS "
            "(SELECT 1 FROM tasks AS t WHERE t.id = r.id)"
        ).fetchall()
        if orphan_rids:
            if meta["fts"] and _table_exists(conn, "gallery_index_fts"):
                conn.executemany("DELETE FROM gallery_index_fts WHERE rowid = ?", orphan_rids)
            conn.executemany("DELETE FROM gallery_index_rows WHERE rid = ?", orphan_rids)
        return True
    except Exception as error:
        return _fail(conn, error)


def pending(conn, limit: int = 200) -> list[tuple[str, str]]:
    """按创建顺序返回还没进索引的任务行（编号、存储 JSON）。"""
    return conn.execute(
        "SELECT t.id, t.data FROM tasks AS t LEFT JOIN gallery_index_rows AS r ON r.id = t.id "
        "WHERE r.id IS NULL ORDER BY t.created, t.id LIMIT ?",
        (max(1, int(limit)),),
    ).fetchall()


def is_ready(conn) -> bool:
    """索引是否已完整回填；不可用或没建完都返回 False。"""
    try:
        meta = _meta(conn)
        return bool(meta and meta["ready"])
    except Exception as error:
        LOGGER.warning("图库索引状态读取失败，搜索将退回全表扫描：%s", error)
        return False


def mark_ready(conn) -> bool:
    """首次回填完成后标记就绪；失败说明索引仍不可靠。"""
    try:
        conn.execute(
            "UPDATE gallery_index_meta SET ready = 1, updated = ? WHERE id = 1 AND ready = 0",
            (time.time(),),
        )
        return True
    except Exception as error:
        return _fail(conn, error)


def candidates(conn, words: Iterable[str], limit: int = CANDIDATE_LIMIT):
    """返回可能命中全部关键词的任务编号集合；None 表示应退回全表扫描。

    候选一定覆盖 GalleryQuery.accepts 的所有真实命中，但可能更多；调用方必须
    继续用 accepts 做最终判定，才能保持与旧路径完全一致的语义。
    """
    try:
        meta = _meta(conn)
        if meta is None or not meta["ready"]:
            return None
        terms = [str(word) for word in words if word]
        if not terms or any("\x00" in term for term in terms):
            return None
        if (
            meta["fts"]
            and _table_exists(conn, "gallery_index_fts")
            and all(len(term) >= TRIGRAM_MINIMUM for term in terms)
        ):
            ids = _fts_candidates(conn, terms, int(limit) + 1)
        else:
            ids = _plain_candidates(conn, terms, int(limit) + 1)
        if len(ids) > int(limit):
            return None
        return set(ids)
    except Exception as error:
        LOGGER.warning("图库索引候选查询失败，本次退回全表扫描：%s", error)
        return None


def invalidate(conn, *, stale=False) -> bool:
    """写入索引失败时把索引标成未就绪，后续搜索退回全表扫描。

    只改状态位、不立即删行；若旧正文可能过时，标记下次启动重新回填。
    """
    try:
        conn.execute(
            "UPDATE gallery_index_meta SET version=CASE WHEN ? THEN 0 ELSE version END, "
            "ready=0, updated=? WHERE id=1", (int(stale), time.time()),
        )
        return True
    except Exception as error:
        LOGGER.warning("图库索引降级标记写入失败：%s", error)
        return False


def fts_available(conn) -> bool:
    """运行时探测 FTS5 trigram 是否可建、可写；失败就用普通表。

    探测在临时库里做：主库要等到第一次写入索引正文时才建虚拟表，
    空库因此不会多出 FTS 的影子表。
    """
    try:
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS temp.gallery_index_fts_probe "
            "USING fts5(body, tokenize='trigram')"
        )
        conn.execute("INSERT INTO temp.gallery_index_fts_probe (body) VALUES ('fts probe')")
        conn.execute("DELETE FROM temp.gallery_index_fts_probe WHERE body = 'fts probe'")
        return True
    except sqlite3.Error as error:
        LOGGER.warning("图库索引的 FTS5 trigram 不可用，改用普通表：%s", error)
        return False
    finally:
        try:
            conn.execute("DROP TABLE IF EXISTS temp.gallery_index_fts_probe")
        except sqlite3.Error:
            pass


def _meta(conn):
    """读取当前索引元数据；结构版本不匹配时视同没有索引。"""
    row = conn.execute("SELECT version, ready, fts FROM gallery_index_meta WHERE id = 1").fetchone()
    if row is None or int(row[0]) != SCHEMA_VERSION:
        return None
    return {"ready": bool(row[1]), "fts": bool(row[2])}


def _create_tables(conn):
    conn.execute(
        "CREATE TABLE IF NOT EXISTS gallery_index_meta ("
        "id INTEGER PRIMARY KEY CHECK (id = 1), "
        "version INTEGER NOT NULL, ready INTEGER NOT NULL DEFAULT 0, "
        "fts INTEGER NOT NULL DEFAULT 0, updated REAL NOT NULL DEFAULT 0)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS gallery_index_rows ("
        "rid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, body TEXT NOT NULL, display TEXT)"
    )


def _reset(conn) -> bool:
    """清空普通表并尽量移除旧 FTS 表；返回 FTS 是否干净可用。"""
    clean = True
    try:
        conn.execute("DROP TABLE IF EXISTS gallery_index_fts")
    except sqlite3.Error as error:
        LOGGER.warning("旧图库索引 FTS 表删除失败，本次只使用普通表：%s", error)
        clean = False
    conn.execute("DELETE FROM gallery_index_rows")
    return clean


def _ensure_fts(conn) -> bool:
    """按需建 FTS 虚拟表；建不出来就由调用方降级为普通表。"""
    if _table_exists(conn, "gallery_index_fts"):
        return True
    try:
        conn.execute(
            "CREATE VIRTUAL TABLE gallery_index_fts USING fts5(body, tokenize='trigram')"
        )
        return True
    except sqlite3.Error as error:
        LOGGER.warning("图库索引的 FTS 表建立失败，改用普通表：%s", error)
        return False


def _validate_fts(conn):
    """确认 FTS 表还能读；损坏时永久降级为普通表，避免候选漏行。"""
    try:
        conn.execute("SELECT rowid FROM gallery_index_fts LIMIT 1").fetchone()
    except sqlite3.Error as error:
        LOGGER.warning("图库索引的 FTS 表损坏，降级为普通表继续工作：%s", error)
        conn.execute(
            "UPDATE gallery_index_meta SET fts = 0, updated = ? WHERE id = 1",
            (time.time(),),
        )


def _table_exists(conn, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _plain_candidates(conn, terms: list[str], limit: int) -> list[str]:
    """普通表的 instr 子串预筛；比 matches 的词边界规则宽松，是安全超集。"""
    clauses = " AND ".join("instr(r.body, ?) > 0" for _ in terms)
    sql = (
        "SELECT r.id FROM gallery_index_rows AS r WHERE "
        + clauses
        + " UNION ALL SELECT t.id FROM tasks AS t LEFT JOIN gallery_index_rows AS r ON r.id = t.id "
        "WHERE r.id IS NULL LIMIT ?"
    )
    return [row[0] for row in conn.execute(sql, (*terms, limit))]


def _fts_candidates(conn, terms: list[str], limit: int) -> list[str]:
    """FTS5 trigram 子串预筛；词都用短语引号包住，避免被当成 FTS 查询语法。"""
    expression = " AND ".join(_phrase(term) for term in terms)
    # MATCH 左侧必须写表名本体：SQLite 不接受用别名参与 MATCH。
    sql = (
        "SELECT r.id FROM gallery_index_fts JOIN gallery_index_rows AS r "
        "ON r.rid = gallery_index_fts.rowid WHERE gallery_index_fts MATCH ? "
        "UNION ALL SELECT t.id FROM tasks AS t LEFT JOIN gallery_index_rows AS r ON r.id = t.id "
        "WHERE r.id IS NULL LIMIT ?"
    )
    return [row[0] for row in conn.execute(sql, (expression, limit))]


def _phrase(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _fail(conn, error) -> bool:
    """索引出错只降级并记日志；禁用 FTS 与就绪标记，绝不向调用方抛异常。"""
    LOGGER.warning("图库索引写入失败，搜索将退回全表扫描：%s", error)
    try:
        conn.execute(
            "UPDATE gallery_index_meta SET version=0, ready=0, fts=0, updated=? WHERE id=1",
            (time.time(),),
        )
    except Exception as reset_error:
        LOGGER.warning("图库索引降级标记也写入失败：%s", reset_error)
    return False
