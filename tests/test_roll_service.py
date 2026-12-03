"""重画准备规则验证来源、种子与不可变图片，不使用框架或网络。"""

from dataclasses import FrozenInstanceError, asdict, replace
from unittest.mock import Mock

import pytest
from kira_plugin_nai_studio.core.domain import DirectorReference, ImageRequest
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.roll_service import RollService, RollSource, roll_record


def caller(user="alice"):
    return CallerIdentity("chat", user, "chat:gm:room")


def source(**changes):
    return RollSource(caller().owner, "gallery", "saved-picture", ImageRequest("nai4c", "final words", seed=42), **changes)


def service(value=None):
    reader = Mock(return_value=value or source())
    validator = Mock()
    return RollService(reader, validate_image=validator), reader, validator


def test_nested_task_request_keeps_queued_image_live_after_restart(tmp_path):
    repo = Repository(tmp_path)
    identity = repo.reference(caller().owner, b"queued image")
    request = asdict(ImageRequest("nai4c", "words", reference=identity))
    job = repo.enqueue([{"owner": caller().owner, "request": request}])[0]
    restarted = Repository(tmp_path)
    assert identity in restarted.live_references()
    assert restarted.purge_orphan_references(0) == 0
    assert restarted.reference_path(identity).read_bytes() == b"queued image"
    restarted.delete_tasks([job["id"]])
    assert restarted.purge_orphan_references(0) == 1


def test_legacy_and_nested_reference_shapes_are_both_protected(tmp_path):
    repo = Repository(tmp_path)
    legacy = repo.reference(caller().owner, b"legacy")
    nested = repo.reference(caller().owner, b"nested")
    repo.enqueue([{"owner": caller().owner, "request": {}, "reference": legacy},
                  {"owner": caller().owner, "request": {"reference": nested}}])
    assert {legacy, nested} <= repo.live_references()
    assert repo.purge_orphan_references(0) == 0


def test_default_roll_only_changes_seed_and_keeps_source_seed():
    logic, reader, _ = service()
    plan = logic.prepare(caller(), "gallery", "saved-picture", count=3)
    assert plan.count == 3 and plan.request.seed == 0
    assert plan.source.request.seed == 42 and plan.provenance["seed"] == 42
    before, after = asdict(plan.source.request), asdict(plan.request)
    before.pop("seed")
    after.pop("seed")
    assert before == after
    reader.assert_called_once_with(caller(), "gallery", "saved-picture")
    with pytest.raises(FrozenInstanceError):
        plan.source.identity = "edited"


def test_explicit_seed_and_public_record_do_not_expose_owner_or_bytes():
    logic, _, _ = service()
    plan = logic.prepare(caller(), "gallery", "saved-picture", seed=4294967295)
    record = roll_record(plan)
    assert record["request"]["seed"] == 4294967295
    assert "reference" not in record["request"] and "owner" not in record
    record["source_roll"]["assets"].append("other")
    assert plan.provenance["assets"] == []


@pytest.mark.parametrize("count", [0, -1, 5, 1.5, True, "2", None])
def test_count_never_silently_clamps_and_bad_values_do_not_read_source(count):
    logic, reader, _ = service()
    with pytest.raises(ValueError, match="张数"):
        logic.prepare(caller(), "gallery", "saved-picture", count=count, max_count=4)
    reader.assert_not_called()


@pytest.mark.parametrize("seed", [False, None, -1, 4294967296, "42", 1.5])
def test_bad_seed_does_not_read_source(seed):
    logic, reader, _ = service()
    with pytest.raises(ValueError):
        logic.prepare(caller(), "gallery", "saved-picture", seed=seed)
    reader.assert_not_called()


@pytest.mark.parametrize("changes", [{"owner": caller("bob").owner}, {"identity": "other"},
                                      {"kind": "recipe"}, {"revision": True}])
def test_source_adapter_cannot_return_a_foreign_or_different_record(changes):
    logic, _, _ = service(replace(source(), **changes))
    with pytest.raises(ValueError):
        logic.prepare(caller(), "gallery", "saved-picture")


def test_recipe_name_resolves_to_a_stable_id_and_revision_without_fixed_seed_roll():
    value = replace(source(), kind="recipe", identity="stable", revision=4)
    logic, _, _ = service(value)
    plan = logic.prepare(caller(), "recipe", "a name")
    assert plan.source.identity == "stable" and plan.source.revision == 4
    assert plan.request.seed == 0 and plan.source.request.seed == 42


def test_all_original_picture_bytes_and_director_order_are_preserved():
    request = ImageRequest("nai4c", "final words", reference="a" * 64, vibe=True,
                           director=(DirectorReference(strength=0.2), DirectorReference(strength=0.8)))
    value = replace(source(), request=request, image_data=b"image", vibe_data=(b"vibe",),
                    director_data=(b"first", b"second"), asset_ids=("asset",))
    logic, _, validator = service(value)
    plan = logic.prepare(caller(), "gallery", "saved-picture")
    assert plan.source.director_data == (b"first", b"second")
    assert [call.args[0] for call in validator.call_args_list] == [b"image", b"vibe", b"first", b"second"]
    assert plan.request.vibe and len(plan.request.director) == 2


@pytest.mark.parametrize("changes", [{"request": ImageRequest("nai4c", "words", vibe=True)},
                                      {"image_data": b"unused"}, {"director_data": (b"unused",)},
                                      {"vibe_data": b"unused"}])
def test_missing_or_extra_pictures_cannot_silently_change_the_use(changes):
    logic, _, _ = service(replace(source(), **changes))
    with pytest.raises(ValueError, match="用途"):
        logic.prepare(caller(), "gallery", "saved-picture")


def test_bad_caller_or_kind_does_not_read_source():
    logic, reader, _ = service()
    with pytest.raises(ValueError):
        logic.prepare({}, "gallery", "saved-picture")
    with pytest.raises(ValueError):
        logic.prepare(caller(), "last", "saved-picture")
    reader.assert_not_called()
