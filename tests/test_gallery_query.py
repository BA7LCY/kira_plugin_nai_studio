"""图库筛选的纯规则与真实分页回归，不使用网络或框架。"""

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from kira_plugin_nai_studio.core.gallery_query import GalleryQuery
from kira_plugin_nai_studio.core.metadata import read as read_metadata
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.search import window
from kira_plugin_nai_studio.tests.test_gallery import PNG, finish, png_with_comment, request


@pytest.mark.parametrize("changes", [
    {"query": None}, {"query": False}, {"query": "x" * 513},
    {"query": ",".join(str(i) for i in range(17))}, {"batch": []}, {"batch": "x" * 81},
    {"date_from": "2026-2-01"}, {"date_to": "2026-02-30"}, {"date_from": "9999-12-31"},
    {"date_from": "2026-11-22", "date_to": "2026-11-20"},
])
def test_invalid_gallery_filters_are_rejected(changes):
    with pytest.raises(ValueError):
        GalleryQuery(**changes)


def test_query_reuses_tag_boundaries_and_ignores_unknown_fields():
    query = GalleryQuery("CAT, 蓝色")
    assert query.accepts({"prompt": "cat_ears, 蓝色", "model": "nai4"}, {})
    assert not query.accepts({"prompt": "catalog, 蓝色"}, {})
    assert not GalleryQuery("secret").accepts({}, {"owner": "secret", "request": {"other": "secret"}})
    assert GalleryQuery("style, piece").accepts({}, {"preset": "style", "fragments": [{"name": "piece"}]})
    assert not GalleryQuery("needle").accepts({}, {"request": ["needle"], "fragments": True})


def test_blank_filters_keep_the_unfiltered_fast_path(tmp_path):
    repo = Repository(tmp_path)
    finish(repo)
    with patch("kira_plugin_nai_studio.core.repository.gallery_index.candidates",
               side_effect=AssertionError("空筛选不应进入全文匹配")):
        assert repo.gallery(query="  ")["total"] == 1
        assert len(repo.gallery_items()) == 1


def test_gallery_searches_metadata_instead_of_overridden_request_fields(tmp_path):
    repo = Repository(tmp_path)
    first = finish(repo, prompt="discarded", metadata={"prompt": "blue sky"})
    assert repo.gallery(query="discarded")["total"] == 0
    page = repo.gallery(query="sky")
    assert [item["id"] for item in page["items"]] == [first["id"]]
    assert page["items"][0]["prompt"] == "blue sky"


def test_gallery_filters_completed_metadata_without_reading_original(tmp_path):
    repo = Repository(tmp_path)
    item = repo.enqueue([{"owner": "alice", "request": request(prompt="stale"), "batch": "one"}])[0]
    data = png_with_comment({"prompt": "actual flower", "uc": "bad hands"})
    repo.transition(item, "done", image_metadata=read_metadata(data))
    path = repo.write_image(item["id"], data)
    before = repo.job(item["id"])
    with patch.object(Path, "read_bytes", side_effect=AssertionError("图库不得回读原图")) as reader:
        assert repo.gallery(query="flower, hands")["total"] == 1
        assert repo.gallery(query="stale")["total"] == 0
        assert repo.job(item["id"], "alice")["request"]["prompt"] == "stale"
        assert repo.gallery(query="flower")["items"][0]["batch"] == "one"
    reader.assert_not_called()
    assert repo.job(item["id"]) == before
    assert path.read_bytes() == data


def test_gallery_does_not_backfill_file_comment_without_stored_metadata(tmp_path):
    repo = Repository(tmp_path)
    item = repo.enqueue([{"owner": "alice", "request": request(prompt="stale")}])[0]
    data = png_with_comment({"prompt": "actual flower", "uc": "bad hands"})
    repo.transition(item, "done")
    path = repo.write_image(item["id"], data)
    before = repo.job(item["id"])
    with patch.object(Path, "read_bytes", side_effect=AssertionError("缺摘要不能回读旧文件")) as reader:
        for _ in range(2):
            assert repo.gallery(query="flower, hands")["total"] == 0
            assert repo.gallery(query="stale")["total"] == 1
    reader.assert_not_called()
    assert repo.job(item["id"]) == before
    assert path.read_bytes() == data


def test_filtered_pages_count_all_matches_past_missing_files_and_sql_windows(tmp_path):
    repo = Repository(tmp_path)
    jobs = repo.enqueue([{"owner": "alice", "request": request(prompt="hidden needle"), "batch": "one"}
                         for _ in range(300)])
    for item in jobs[:8]:
        repo.write(repo.image_path(item["id"]), PNG)
    repo.write(repo.image_path(jobs[-1]["id"]), PNG)
    repo.transition(jobs[-1], "done", image_metadata={"prompt": "different"})
    page = repo.gallery(query="needle", offset=3, limit=3)
    assert page["total"] == 8
    assert [item["id"] for item in page["items"]] == [item["id"] for item in jobs[2:5][::-1]]
    assert page["more"]
    assert not repo.gallery(query="needle", offset=7, limit=3)["more"]
    assert repo.gallery(query="needle", offset=20)["items"] == []
    assert len(repo.gallery_items(query="needle")) == 8
    assert repo.gallery_items(query="needle", limit=0) == []


def test_owner_favorites_and_batch_are_combined_with_keywords(tmp_path):
    repo = Repository(tmp_path)
    alice = finish(repo, prompt="needle")
    bob = finish(repo, owner="bob", prompt="needle")
    repo.transition(alice, "done", batch="first")
    repo.transition(bob, "done", batch="first")
    repo.favorite_gallery_image(alice["id"], True)
    page = repo.gallery(owner="alice", favorites=True, batch="first", query="needle")
    assert [item["id"] for item in page["items"]] == [alice["id"]]
    assert repo.gallery(owner="bob", favorites=True, batch="first")["total"] == 0
    assert Repository(tmp_path).gallery(owner="alice", batch="first")["total"] == 1
    assert repo.gallery(batch="' OR 1=1 --")["total"] == 0
    assert repo.gallery(batch="first")["total"] == 2


def test_date_range_includes_both_calendar_days_and_excludes_next_midnight(tmp_path):
    repo = Repository(tmp_path)
    before, start, last = [window(date=value)[0] for value in ("2026-11-19", "2026-11-20", "2026-11-22")]
    finish(repo, created=before)
    one = finish(repo, created=start)
    two = finish(repo, created=last - 0.01)
    finish(repo, created=last)
    page = repo.gallery(date_from="2026-11-20", date_to="2026-11-21")
    assert [item["id"] for item in page["items"]] == [two["id"], one["id"]]
    assert page["total"] == 2
    assert repo.gallery(date_from="2026-11-22")["total"] == 1
    assert repo.gallery(date_to="2026-11-19")["total"] == 1


def test_filtered_gallery_streams_index_without_metadata_writes(tmp_path):
    repo = Repository(tmp_path)
    jobs = repo.enqueue([{"owner": "alice", "request": request(prompt="needle")} for _ in range(300)])
    for item in jobs:
        repo.write(repo.image_path(item["id"]), PNG)
    with repo.connect() as db:
        before = db.execute("SELECT id, data FROM tasks ORDER BY id").fetchall()
    chunks, sqls = [], []
    real_connect = repo.connect

    class CursorSpy:
        def __init__(self, raw):
            self.raw = raw

        def fetchmany(self, size):
            rows = self.raw.fetchmany(size)
            chunks.append((size, len(rows)))
            return rows

        def __iter__(self):
            for row in self.raw:
                chunks.append((1, 1))
                yield row

        def fetchall(self):
            raise AssertionError("候选游标不得一次性物化")

    class ConnectionSpy:
        def __init__(self, raw):
            self.raw = raw

        def execute(self, *args, **kwargs):
            cursor = self.raw.execute(*args, **kwargs)
            if args and args[0].startswith("SELECT t.id, g.display,"):
                return CursorSpy(cursor)
            return cursor

        def __getattr__(self, name):
            return getattr(self.raw, name)

    @contextmanager
    def watched_connect():
        with real_connect() as db:
            db.set_trace_callback(sqls.append)
            yield ConnectionSpy(db)

    with patch.object(repo, "connect", watched_connect), patch.object(
        Path, "read_bytes", side_effect=AssertionError("图库扫描不得回读原图")
    ) as reader, patch.object(json, "loads", wraps=json.loads) as decode:
        page = repo.gallery(query="needle", limit=2)
    reader.assert_not_called()
    assert decode.call_count == 2
    assert page["total"] == 300 and len(page["items"]) == 2 and page["more"]
    assert chunks and max(size for size, _ in chunks) <= 256
    assert max(count for _, count in chunks) <= 256
    assert sum(count for _, count in chunks) == 300
    assert sum(count > 0 for _, count in chunks) >= 2
    assert not [sql for sql in sqls if sql.strip().split(None, 1)[0].upper()
                in {"UPDATE", "INSERT", "DELETE", "REPLACE"}]
    with repo.connect() as db:
        after = db.execute("SELECT id, data FROM tasks ORDER BY id").fetchall()
    assert after == before
    assert all(json.loads(data)["request"]["prompt"] == "needle" for _, data in after)
