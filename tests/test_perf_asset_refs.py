"""素材引用索引保护历史路径、更新和删除。"""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.repository import Repository


def test_unsupported_database_is_refused_before_any_change(tmp_path):
    path = tmp_path / "studio.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO tasks VALUES ('old')")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="全新安装"):
        Repository(tmp_path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before


def test_reference_index_survives_restart_and_transactional_updates(tmp_path):
    legacy = {"id": "legacy", "owner": "alice", "state": "done", "created": 1,
              "vibe": "keep", "director": ["keep", "keep"],
              "source_images": {"parameters": "parameters", "vibe": ["keep"],
                                "director": ["other", ["ignore"]]}}
    repo = Repository(tmp_path)
    with repo.connect() as db:
        db.execute("INSERT INTO tasks VALUES(?,?,?,?,?,?)", Repository._task_row(legacy))
    repo = Repository(tmp_path)
    new = {**legacy, "id": "new", "owner": "bob", "request": {"reference": "keep"}}
    with repo.connect() as db:
        db.execute("INSERT INTO tasks VALUES(?,?,?,?,?,?)", repo._task_row(new))

    def used(db, reference, owner="alice"):
        asset = SimpleNamespace(id="test", owner=owner, image_reference=reference)
        return [item.source_id for item in AssetRepository._uses(db, asset)]

    with repo.connect() as db, patch.object(json, "loads", side_effect=AssertionError("不得解码历史任务")):
        assert used(db, "keep") == ["legacy"]
        assert used(db, "keep", "bob") == ["new"]
        assert used(db, "parameters") == ["legacy"]
        assert used(db, "other") == ["legacy"]
        assert used(db, "ignore") == []
        plan = list(db.execute("EXPLAIN QUERY PLAN SELECT t.id FROM task_asset_refs AS r "
                               "CROSS JOIN tasks AS t ON t.id=r.task_id WHERE r.reference=? AND t.owner=?",
                               ("keep", "alice")))
        assert any("task_asset_ref_lookup" in row[-1] for row in plan)
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE tasks SET data=? WHERE id='legacy'", (json.dumps(
            {"vibe": '["new-value"]', "director": {"not-an-array": "ignore"}}
        ),))
        assert used(db, "keep") == []
        assert used(db, '["new-value"]') == ["legacy"]
        db.execute("UPDATE tasks SET data=? WHERE id='legacy'", (json.dumps({"vibe": ["new-value"]}),))
        assert used(db, '["new-value"]') == []
        assert used(db, "new-value") == ["legacy"]
        db.rollback()
        assert used(db, "keep") == ["legacy"]
        db.execute("DELETE FROM tasks WHERE id='legacy'")
        assert used(db, "keep") == []
        assert db.execute("SELECT COUNT(*) FROM task_asset_refs WHERE task_id='legacy'").fetchone() == (0,)
