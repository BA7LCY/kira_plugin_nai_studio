"""分页下的预设写入不读取整份文档，保留校验与旧操作顺序。"""

from unittest.mock import patch

import pytest
from kira_plugin_nai_studio.core.domain import CATEGORIES
from kira_plugin_nai_studio.core.repository import Conflict, Repository


def style(identity, name, model="nai4", **extra):
    return {"id": identity, "name": name, "model": model, "artist_prompt": "tree", **extra}


def fragment(identity, name, model="nai4", **extra):
    return {"id": identity, "name": name, "model": model, "prompt": "tree", **extra}


def test_copy_suggests_free_scope_name_without_mutating_or_loading(tmp_path):
    repo = Repository(tmp_path)
    original = repo.save_presets(0, {"presets": [style("source", "树", shared=True),
                                 style("blocked", "树 (2)", "nai5")], "fragments": [], "defaults": {}})
    with patch.object(repo, "document", side_effect=AssertionError("不应读全库")):
        copy = repo.copy_preset_draft("source", "nai5")
        assert copy["kind"] == "presets"
        assert copy["item"]["name"] == "树 (3)"
        assert copy["item"]["model"] == "nai5"
        assert repo.copy_preset_draft("unknown") is None
        with pytest.raises(ValueError, match="模型无效"):
            repo.copy_preset_draft("source", "unknown")
    assert repo.presets() == original


def test_preset_upsert_conflict_duplicate_and_default(tmp_path):
    repo = Repository(tmp_path)
    rev = repo.save_presets(0, {"presets": [style("default", "树"), style("other", "花", "nai5")],
                               "fragments": [fragment("used", "已占用")],
                               "defaults": {"nai4": "default"}})["revision"]
    with patch.object(repo, "document", side_effect=AssertionError("不应读全库")):
        update = lambda item: {"op": "upsert", "kind": "presets", "item": item}  # noqa: E731
        with pytest.raises(ValueError, match="不能重复"):
            repo.patch_one_preset_op(rev, update(style("new", "花", shared=True)))
        with pytest.raises(ValueError, match="ID 不能重复"):
            repo.patch_one_preset_op(rev, update(style("used", "空位")))
        with pytest.raises(Conflict):
            repo.patch_one_preset_op(rev - 1, update(style("new", "新")))
        rev = repo.patch_one_preset_op(rev, update(style("default", "树", "nai5")))
        rev = repo.patch_one_preset_op(rev, update(style("new", "新")))
    doc = repo.presets()
    assert doc["revision"] == rev
    assert doc["defaults"]["nai4"] == ""
    assert [item["id"] for item in doc["presets"]] == ["new", "default", "other"]


def test_category_target_validation_and_filtered_relative_position(tmp_path):
    repo = Repository(tmp_path)
    first, second = CATEGORIES[:2]
    rev = repo.save_presets(0, {"presets": [], "defaults": {}, "fragments": [
        fragment("a", "甲", category=first), fragment("hidden", "不可见", category=second),
        fragment("b", "乙", category=first), fragment("c", "丙", category=first),
    ]})["revision"]
    with patch.object(repo, "document", side_effect=AssertionError("不应读全库")):
        op = {"op": "move", "kind": "fragments", "ids": ["a", "absent"], "category": second}
        with pytest.raises(ValueError, match="不存在"):
            repo.patch_one_preset_op(rev, op)
        assert repo.entry("a")["item"]["category"] == first
        rev = repo.patch_one_preset_op(rev, {"op": "place", "kind": "fragments", "id": "a", "relative_id": "b"})
        rev = repo.patch_one_preset_op(rev, {**op, "ids": ["c"]})
    doc = repo.presets()
    assert doc["revision"] == rev
    assert [item["id"] for item in doc["fragments"]] == ["hidden", "b", "a", "c"]
    assert doc["fragments"][-1]["category"] == second


def test_backup_presets_are_ordered_and_detached_without_document_cache(tmp_path):
    repo = Repository(tmp_path)
    repo.save_presets(0, {"presets": [style("z", "树"), style("a", "花")], "defaults": {},
                          "fragments": [fragment("f", "片段", category=CATEGORIES[0])]})
    repo._forget_cache()
    with patch.object(repo, "document", side_effect=AssertionError("不克隆整库文档")):
        export = repo.backup_preset_entries()
        assert [(item["kind"], item["id"]) for item in export] == [
            ("presets", "z"), ("presets", "a"), ("fragments", "f"),
        ]
        export[0]["name"] = "不应修改仓库"
        assert repo.backup_preset_entries()[0]["name"] == "树"
        assert repo._document is None
