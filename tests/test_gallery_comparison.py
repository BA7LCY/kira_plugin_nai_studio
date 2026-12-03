"""只读比较纯规则：真实缺失值、编号边界及不变来源回归。"""

from copy import deepcopy

import pytest
from kira_plugin_nai_studio.core.gallery_comparison import (
    GalleryComparisonService,
    comparison_ids,
    known_comparison_fields,
)
from kira_plugin_nai_studio.tests.test_invocation import caller


@pytest.mark.parametrize("ids", [None, "ab", [], ["a"], ["a"] * 5, ["a", "a"], ["a", "../b"], ["a", ""], ["a", 0], ["a", "x" * 81]])
def test_invalid_selections_do_not_read(ids):
    service = GalleryComparisonService(lambda *_: pytest.fail("不应读取无效编号"))
    with pytest.raises(ValueError):
        service.compare(caller(), ids)


def test_known_zero_empty_values_and_unknowns_are_not_defaulted():
    result = known_comparison_fields({"seed": 0, "scale": 0, "negative_prompt": "", "width": 0,
                                      "height": None, "owner": "private", "reference": "hidden"})
    assert result == {"negative_prompt": "", "seed": 0, "scale": 0}
    assert known_comparison_fields({"seed": True, "steps": False, "scale": float("inf"), "width": "512"}) == {}
    assert known_comparison_fields({"scale": 10 ** 1000}) == {}


def test_comparison_preserves_order_and_missing_is_not_zero():
    source = {"a": {"seed": 0, "prompt": "one", "negative_prompt": ""}, "b": {"prompt": "two"}}
    before = deepcopy(source)
    seen = []
    def read(actor, identity):
        seen.append((actor, identity))
        return {"id": identity, "fields": source[identity], "owner": "private"}
    result = GalleryComparisonService(read).compare(caller(), ["b", "a"])
    assert [item["id"] for item in result["items"]] == ["b", "a"]
    seed = next(row for row in result["rows"] if row["field"] == "seed")
    assert seed == {"field": "seed", "values": [None, 0], "different": True}
    assert all("owner" not in item for item in result["items"])
    assert [pair[1] for pair in seen] == ["b", "a"]
    assert source == before
    result["items"][1]["fields"]["prompt"] = "changed"
    assert source == before


def test_all_four_images_and_equal_values_do_not_get_a_quality_score():
    service = GalleryComparisonService(lambda _, identity: {"id": identity, "fields": {"sampler": "euler", "seed": 7}})
    result = service.compare(caller(), ["a", "b", "c", "d"])
    assert len(result["items"]) == 4
    assert all(not row["different"] for row in result["rows"])
    assert set(result) == {"items", "rows"}
    assert comparison_ids(["a", "b"]) == ("a", "b")


def test_invalid_actor_or_mismatched_reader_is_rejected():
    service = GalleryComparisonService(lambda *_: {"id": "other", "fields": {}})
    with pytest.raises(ValueError):
        service.compare(None, ["a", "b"])
    with pytest.raises(ValueError):
        service.compare(caller(), ["a", "b"])
