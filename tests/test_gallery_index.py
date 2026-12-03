"""图库检索索引回归：建表时机、候选超集、降级与备份表枚举。

索引只负责挑出“可能命中”的候选，最终是否命中仍由 GalleryQuery.accepts
判定；因此这里既验证候选可以比真实命中多，也验证最终结果必须与全表扫描
完全一致。整个文件只使用临时目录，不依赖网络或宿主环境。
"""

from __future__ import annotations

import json
import sqlite3

import pytest
from kira_plugin_nai_studio.core import gallery_index
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.tests.test_gallery import finish


def tables(connection):
    """返回当前库里的表名集合；FTS 的影子表也在此列。"""
    return {
        name
        for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }


def add_task(connection, identity, created=0.0):
    """插入一条最小可用的任务行；pending 和候选的 UNION 分支都依赖 tasks。"""
    payload = json.dumps({"id": identity}, ensure_ascii=False)
    connection.execute(
        "INSERT INTO tasks (id, created, data) VALUES (?, ?, ?)",
        (identity, created, payload),
    )


@pytest.fixture
def index_connection(tmp_path):
    """索引级测试用的独立连接；candidates 的 UNION 分支要求 tasks 表存在。"""
    connection = sqlite3.connect(tmp_path / "gallery_index.sqlite3")
    connection.execute(
        "CREATE TABLE tasks (id TEXT PRIMARY KEY, created REAL NOT NULL, data TEXT NOT NULL)"
    )
    try:
        yield connection
    finally:
        connection.close()


def table_snapshot(repo, *, excluded=()):
    """照 tests/test_backup.py 的枚举方式，跳过没有 rowid 的 FTS5 影子表。"""
    with repo.connect() as db:
        names = [
            name
            for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            if name not in excluded and not name.startswith("gallery_index_fts")
        ]
        return {
            name: db.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall() for name in names
        }


def test_ensure_defers_fts_until_first_write(index_connection):
    connection = index_connection
    available = gallery_index.fts_available(connection)
    assert gallery_index.ensure(connection) is True
    assert {"gallery_index_meta", "gallery_index_rows"} <= tables(connection)
    # 空库不建 FTS 虚拟表，只有第一次写入正文才按需创建。
    assert "gallery_index_fts" not in tables(connection)
    assert gallery_index.is_ready(connection) is False
    add_task(connection, "first", created=1.0)
    add_task(connection, "second", created=2.0)
    assert [identity for identity, _ in gallery_index.pending(connection)] == ["first", "second"]

    assert gallery_index.mark_ready(connection) is True
    assert gallery_index.is_ready(connection) is True
    assert (
        gallery_index.remember_many(connection, [("first", "猫咪森林"), ("second", "red dragon")])
        is True
    )
    assert ("gallery_index_fts" in tables(connection)) is available
    assert gallery_index.pending(connection) == []
    assert connection.execute(
        "SELECT version, ready FROM gallery_index_meta WHERE id = 1"
    ).fetchone() == (gallery_index.SCHEMA_VERSION, 1)


def test_candidates_match_long_chinese_english_and_short_terms(index_connection):
    connection = index_connection
    assert gallery_index.ensure(connection) is True
    assert (
        gallery_index.remember_many(
            connection,
            [
                ("zh", "猫咪森林 一个女孩"),
                ("en", "a red dragon, solo"),
                ("short", "猫咪 与 猫"),
            ],
        )
        is True
    )
    assert gallery_index.mark_ready(connection) is True

    # 4 个汉字和英文单词都达到 trigram 的最小长度。
    assert gallery_index.candidates(connection, ["猫咪森林"]) == {"zh"}
    assert gallery_index.candidates(connection, ["dragon"]) == {"en"}
    # 2 个汉字短于 trigram，candidates 会改走普通表的 instr 子串匹配。
    assert gallery_index.candidates(connection, ["猫咪"]) == {"zh", "short"}


def test_candidates_are_a_safe_superset_and_pages_match_full_scan(tmp_path):
    repo = Repository(tmp_path)
    boundary = finish(repo, prompt="cat_ears, solo", created=100.0)
    inside = finish(repo, prompt="catalog, solo", created=200.0)
    second = finish(repo, prompt="cat girl, red", created=300.0)
    finish(repo, prompt="blue sky", created=400.0)

    with repo.connect() as db:
        candidates = gallery_index.candidates(db, ["cat"])
    # "catalog" 不是词边界命中，但子串预筛会把它算进候选；这是安全的超集。
    assert candidates == {boundary["id"], inside["id"], second["id"]}

    indexed = {
        "page": repo.gallery(query="cat", limit=1),
        "page2": repo.gallery(query="cat", offset=1, limit=1),
        "all": repo.gallery_items(query="cat"),
    }
    assert [item["id"] for item in indexed["page"]["items"]] == [second["id"]]
    assert [item["id"] for item in indexed["page2"]["items"]] == [boundary["id"]]
    assert [item["id"] for item in indexed["all"]] == [second["id"], boundary["id"]]
    assert indexed["page"]["total"] == 2
    assert indexed["page"]["more"] is True
    assert indexed["page2"]["more"] is False

    # 关掉索引后走全表扫描，分页、总数、偏移和更多标记都必须一模一样。
    with repo.connect() as db:
        assert gallery_index.invalidate(db) is True
    assert repo.gallery(query="cat", limit=1) == indexed["page"]
    assert repo.gallery(query="cat", offset=1, limit=1) == indexed["page2"]
    assert repo.gallery_items(query="cat") == indexed["all"]


def test_tasks_missing_from_the_index_come_back_through_the_union(tmp_path):
    repo = Repository(tmp_path)
    indexed = finish(repo, prompt="red dragon", created=100.0)
    fresh = finish(repo, prompt="blue dragon", created=200.0)

    with repo.connect() as db:
        assert gallery_index.forget(db, [fresh["id"]]) is True
        assert [identity for identity, _ in gallery_index.pending(db)] == [fresh["id"]]
        candidates = gallery_index.candidates(db, ["dragon"])
    assert candidates == {indexed["id"], fresh["id"]}

    page = repo.gallery(query="dragon")
    assert [item["id"] for item in page["items"]] == [fresh["id"], indexed["id"]]
    assert page["total"] == 2


def test_forget_and_prune_remove_candidates_and_orphan_rows(index_connection):
    connection = index_connection
    assert gallery_index.ensure(connection) is True
    assert (
        gallery_index.remember_many(connection, [("kept", "森林公主"), ("gone", "森林王子")])
        is True
    )
    add_task(connection, "kept", created=1.0)
    add_task(connection, "gone", created=2.0)
    assert gallery_index.mark_ready(connection) is True
    assert gallery_index.candidates(connection, ["森林"]) == {"kept", "gone"}

    connection.execute("DELETE FROM tasks WHERE id = 'gone'")
    assert gallery_index.forget(connection, ["gone"]) is True
    assert gallery_index.candidates(connection, ["森林"]) == {"kept"}

    # 任务已删除但索引行还在时，候选会短暂多出这个孤儿编号；prune 负责清掉。
    assert gallery_index.remember(connection, "orphan", "森林幽灵") is True
    assert gallery_index.candidates(connection, ["森林"]) == {"kept", "orphan"}
    assert gallery_index.prune(connection) is True
    assert gallery_index.candidates(connection, ["森林"]) == {"kept"}
    assert connection.execute("SELECT id FROM gallery_index_rows ORDER BY id").fetchall() == [
        ("kept",)
    ]
    if "gallery_index_fts" in tables(connection):
        assert connection.execute("SELECT COUNT(*) FROM gallery_index_fts").fetchone() == (1,)


def test_invalidate_makes_candidates_fall_back_to_full_scan(index_connection):
    connection = index_connection
    assert gallery_index.ensure(connection) is True
    assert gallery_index.remember(connection, "zh", "猫咪森林") is True
    add_task(connection, "zh", created=1.0)
    assert gallery_index.mark_ready(connection) is True
    assert gallery_index.candidates(connection, ["猫咪"]) == {"zh"}

    assert gallery_index.invalidate(connection) is True
    assert gallery_index.candidates(connection, ["猫咪"]) is None
    # 直接改状态位也要能触发降级，不依赖 invalidate 的实现细节。
    connection.execute("UPDATE gallery_index_meta SET ready = 1 WHERE id = 1")
    assert gallery_index.candidates(connection, ["猫咪"]) == {"zh"}
    connection.execute("UPDATE gallery_index_meta SET ready = 0 WHERE id = 1")
    assert gallery_index.candidates(connection, ["猫咪"]) is None


def test_broken_rows_table_degrades_repository_to_full_scan(tmp_path):
    repo = Repository(tmp_path)
    boundary = finish(repo, prompt="cat_ears, solo", created=100.0)
    second = finish(repo, prompt="cat girl, red", created=200.0)
    finish(repo, prompt="catalog, solo", created=300.0)
    expected = repo.gallery(query="cat", limit=3)
    assert [item["id"] for item in expected["items"]] == [second["id"], boundary["id"]]
    assert expected["total"] == 2

    with repo.connect() as db:
        # 直接 DROP 会被 ensure() 的 CREATE TABLE IF NOT EXISTS 静默重建，
        # 这里用同名残缺表模拟真实的索引结构损坏。
        db.execute("DROP TABLE gallery_index_rows")
        db.execute("CREATE TABLE gallery_index_rows (id TEXT PRIMARY KEY)")
        assert gallery_index.ensure(db) is False
        assert gallery_index.candidates(db, ["cat"]) is None

    assert repo.gallery(query="cat", limit=3) == expected
    # 重新打开仓库也不能“修好”损坏的索引，搜索必须继续走全表扫描。
    assert Repository(tmp_path).gallery(query="cat", limit=3) == expected


@pytest.mark.parametrize(
    ("term", "texts"),
    [
        ("dragon", ("red dragon", "blue dragon")),
        ("龙", ("红龙", "蓝龙")),
    ],
)
def test_candidates_give_up_when_more_than_the_limit_match(index_connection, term, texts):
    connection = index_connection
    assert gallery_index.ensure(connection) is True
    assert gallery_index.remember_many(connection, [("a", texts[0]), ("b", texts[1])]) is True
    assert gallery_index.mark_ready(connection) is True

    assert gallery_index.candidates(connection, [term]) == {"a", "b"}
    assert gallery_index.candidates(connection, [term], limit=1) is None
    assert gallery_index.candidates(connection, [term], limit=2) == {"a", "b"}


def test_index_without_fts5_still_uses_the_plain_table(index_connection, monkeypatch):
    monkeypatch.setattr(gallery_index, "fts_available", lambda connection: False)
    connection = index_connection
    assert gallery_index.ensure(connection) is True
    assert connection.execute("SELECT fts FROM gallery_index_meta WHERE id = 1").fetchone() == (0,)
    assert "gallery_index_fts" not in tables(connection)
    assert (
        gallery_index.remember_many(connection, [("zh", "猫咪森林"), ("en", "red dragon")]) is True
    )
    assert "gallery_index_fts" not in tables(connection)
    assert gallery_index.mark_ready(connection) is True
    assert gallery_index.candidates(connection, ["dragon"]) == {"en"}
    assert gallery_index.candidates(connection, ["猫咪森林"]) == {"zh"}
    assert gallery_index.candidates(connection, ["猫咪"]) == {"zh"}


def test_gallery_index_shadow_tables_do_not_break_backup_snapshots(tmp_path):
    repo = Repository(tmp_path)
    jobs = [
        finish(repo, prompt=prompt, created=100.0 + index)
        for index, prompt in enumerate(("森林公主", "red dragon"))
    ]

    snapshot = table_snapshot(repo)
    # 反复枚举不能产生新行，也不能因 FTS 影子表没有 rowid 而失败。
    assert table_snapshot(repo) == snapshot
    assert len(snapshot["tasks"]) == len(jobs)
    assert len(snapshot["gallery_index_meta"]) == 1
    rows = snapshot["gallery_index_rows"]
    assert len(rows) == len(jobs)
    assert {row[1] for row in rows} == {job["id"] for job in jobs}
    assert all(row[2] for row in rows)

    with repo.connect() as db:
        shadow = [
            name
            for (name,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name LIKE 'gallery_index_fts%'"
            )
        ]
        fts = db.execute("SELECT fts FROM gallery_index_meta WHERE id = 1").fetchone()[0]
    if fts:
        assert shadow  # 跳过逻辑确实有影子表可跳，而不是碰巧没有 FTS。
