"""方案回归使用独立数据库和合成图片，保存及套用不触发生图。"""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, asdict, replace
from threading import Barrier
from unittest.mock import Mock

import pytest
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.asset_service import AssetService
from kira_plugin_nai_studio.core.assets import AssetInUse, CreationConflict
from kira_plugin_nai_studio.core.client import image_size, verify_image
from kira_plugin_nai_studio.core.domain import DirectorReference, ImageRequest
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.recipe_repository import RecipeRepository
from kira_plugin_nai_studio.core.recipe_service import RecipeService
from kira_plugin_nai_studio.core.recipes import (
    CreationRecipe,
    RecipeInputs,
    RecipeMissing,
    recipe_from_record,
    recipe_record,
)
from kira_plugin_nai_studio.core.repository import Repository


def caller(user="alice"):
    return CallerIdentity("chat", user, "chat:gm:room")


def picture(format="JPEG"):
    stream = io.BytesIO()
    from PIL import Image
    Image.new("RGB", (3, 4), (10, 20, 30)).save(stream, format=format)
    return stream.getvalue()


@pytest.fixture
def components(tmp_path):
    images = Repository(tmp_path)
    assets = AssetRepository(images.connect, clock=lambda: 100.0)
    asset_service = AssetService(assets, images, validate_image=verify_image, image_dimensions=image_size)
    store = RecipeRepository(images.connect, clock=lambda: 200.0)
    service = RecipeService(store, asset_service, identity_factory=lambda: "plan")
    return images, assets, asset_service, store, service


def request(**changes):
    return replace(ImageRequest("nai4c", "a tree", negative_prompt="blur", seed=123), **changes)


def test_save_roundtrip_is_complete_private_and_immutable(components):
    _, _, _, store, service = components
    source = asdict(request())
    saved = service.save(caller(), "  Example  ", source, tags=["风格", "风格"])
    source["prompt"] = "changed outside"
    assert saved.name == "Example" and saved.tags == ("风格",)
    assert saved.request.prompt == "a tree" and saved.request.model == "nai-diffusion-4-5-curated"
    assert saved.seed_policy == "random" and saved.revision == 1
    assert saved.created_at == 200 and saved.updated_at == 200
    assert store.get_recipe(caller().owner, saved.id) == saved
    public = recipe_record(saved)
    assert "owner" not in public and "reference" not in public["request"]
    assert recipe_from_record(caller().owner, json.loads(json.dumps(public))) == saved
    with pytest.raises(FrozenInstanceError):
        saved.name = "changed"
    with pytest.raises(FrozenInstanceError):
        saved.request.prompt = "changed"


def test_same_id_and_name_are_isolated_by_user(components):
    _, _, _, _, service = components
    first = service.save(caller(), "same", request())
    second = service.save(caller("bob"), "same", request(prompt="other"))
    assert first.id == second.id and first.owner != second.owner
    assert service.resolve(caller(), "SAME") == first
    assert service.get(caller("bob"), first.id) == second
    with pytest.raises(RecipeMissing):
        service.get(caller("mallory"), first.id)
    assert service.delete(caller("mallory"), first.id, expected_revision=1) is False
    assert service.page(caller())["total"] == 1


def test_links_and_recipe_save_are_atomic_and_delete_releases_them(components):
    _, assets, pictures, _, service = components
    first = pictures.save_image(caller(), picture(), "image")
    saved = service.save(caller(), "first", request(), inputs=RecipeInputs(image=first.id))
    assert assets.asset_uses(caller().owner, first.id)[0].source_id == saved.id
    with pytest.raises(AssetInUse):
        pictures.delete_asset(caller(), first.id, expected_revision=1)
    with pytest.raises(ValueError, match="不属于"):
        service.save(caller(), "missing", request(), identity=saved.id, expected_revision=1,
                     inputs=RecipeInputs(image="missing"))
    assert service.get(caller(), saved.id) == saved
    assert assets.asset_uses(caller().owner, first.id)
    with pytest.raises(CreationConflict):
        service.delete(caller(), saved.id, expected_revision=0)
    assert service.delete(caller(), saved.id, expected_revision=1)
    assert assets.asset_uses(caller().owner, first.id) == ()
    assert pictures.delete_asset(caller(), first.id, expected_revision=1)


def test_duplicate_name_failure_rolls_back_changed_asset_links(components):
    _, assets, pictures, _, service = components
    first = pictures.save_image(caller(), picture(), "first")
    second = pictures.save_image(caller(), picture("PNG"), "second")
    saved = service.save(caller(), "alpha", request(), inputs=RecipeInputs(image=first.id))
    service.save(caller(), "beta", request(), identity="other")
    with pytest.raises(ValueError, match="同名"):
        service.save(caller(), "BETA", request(), identity=saved.id, expected_revision=1,
                     inputs=RecipeInputs(image=second.id))
    assert service.get(caller(), saved.id) == saved
    assert assets.asset_uses(caller().owner, first.id)
    assert assets.asset_uses(caller().owner, second.id) == ()


def test_store_rechecks_asset_version_in_the_same_transaction(components):
    _, assets, pictures, store, service = components
    asset = pictures.save_image(caller(), picture(), "image")
    candidate = CreationRecipe("plan", caller().owner, "first", request(), inputs=RecipeInputs(image=asset.id))
    pictures.update_metadata(caller(), asset.id, expected_revision=1, description="updated")
    with pytest.raises(CreationConflict, match="素材已更新"):
        store.save_recipe(candidate, expected_revision=0, expected_assets=((asset.id, 1),))
    assert store.get_recipe(caller().owner, "plan") is None
    assert assets.asset_uses(caller().owner, asset.id) == ()
    assert service.save(caller(), "first", request(), inputs=RecipeInputs(image=asset.id)).revision == 1


def test_quota_failure_never_adds_links_or_rewrites_old_records(components):
    images, assets, pictures, _, service = components
    asset = pictures.save_image(caller(), picture(), "image")
    saved = service.save(caller(), "old", request())
    small = RecipeRepository(images.connect, max_document_bytes=1)
    with pytest.raises(ValueError, match="容量"):
        small.save_recipe(replace(saved, inputs=RecipeInputs(image=asset.id)), expected_revision=1)
    assert service.get(caller(), saved.id) == saved
    assert assets.asset_uses(caller().owner, asset.id) == ()


def test_concurrent_updates_have_one_winner(components):
    _, _, _, store, service = components
    saved = service.save(caller(), "first", request())
    barrier = Barrier(2)

    def update(name):
        barrier.wait(timeout=5)
        try:
            return store.save_recipe(replace(saved, name=name), expected_revision=1)
        except CreationConflict:
            return None

    with ThreadPoolExecutor(2) as pool:
        values = list(pool.map(update, ["left", "right"]))
    assert sum(value is not None for value in values) == 1
    assert service.get(caller(), saved.id).revision == 2


def test_default_seed_is_random_but_explicit_zero_and_fixed_choice_are_preserved(components):
    _, _, _, _, service = components
    saved = service.save(caller(), "random", request(seed=123))
    assert service.apply(caller(), saved.id).request.seed == 0
    assert service.apply(caller(), saved.id, explicit={"seed": 7}).request.seed == 7
    fixed = service.save(caller(), "fixed", request(seed=321), identity="fixed", seed_policy="fixed")
    assert service.apply(caller(), fixed.id).request.seed == 321
    assert service.apply(caller(), fixed.id, explicit={"seed": 0}).request.seed == 0
    with pytest.raises(ValueError):
        service.save(caller(), "invalid", request(seed=0), identity="invalid", seed_policy="fixed")


def test_selected_fields_keep_current_values_and_report_explicit_empty_values(components):
    _, _, _, _, service = components
    saved = service.save(caller(), "first", request(width=1024, height=1024, steps=28))
    base = request(prompt="current", negative_prompt="current negative", seed=789)
    applied = service.apply(caller(), saved.id, base, mode="prompts", explicit={"negative_prompt": ""})
    assert applied.request.prompt == "a tree" and applied.request.negative_prompt == ""
    assert applied.request.width == base.width and applied.request.seed == 789
    assert dict(applied.application.field_sources)["negative_prompt"] == "explicit"
    custom = service.apply(caller(), saved.id, base, mode="custom", selected_fields=(field for field in ["steps"]))
    assert custom.request.steps == 28 and custom.request.width == base.width


@pytest.mark.parametrize("mode", ["image", "vibe", "director"])
def test_applying_reads_owned_originals_and_prepared_snapshot_survives_edits(components, mode):
    _, _, pictures, _, service = components
    asset = pictures.save_image(caller(), picture(), "image")
    inputs = RecipeInputs(**{mode: (asset.id,) if mode == "director" else asset.id})
    source = request(vibe=mode == "vibe", director=(DirectorReference("character"),) if mode == "director" else ())
    saved = service.save(caller(), "first", source, inputs=inputs)
    prepared = service.apply(caller(), saved.id)
    assert prepared.inputs == inputs and prepared.assets[0] == asset
    assert (prepared.image_data or prepared.vibe_data or prepared.director_data[0]) == picture()
    service.save(caller(), "renamed", replace(source, prompt="later"), identity=saved.id,
                 expected_revision=1, inputs=inputs)
    pictures.update_metadata(caller(), asset.id, expected_revision=1, name="new name")
    assert prepared.recipe_revision == 1 and prepared.request.prompt == "a tree" and prepared.assets[0].name == "image"
    with pytest.raises(ValueError):
        service.apply(caller("bob"), saved.id)


def test_partial_application_does_not_read_unselected_recipe_pictures(components):
    images, _, pictures, _, service = components
    asset = pictures.save_image(caller(), picture(), "vibe")
    saved = service.save(caller(), "first", request(vibe=True), inputs=RecipeInputs(vibe=asset.id))
    images.write(images.reference_path(asset.image_reference), b"changed")
    with pytest.raises(ValueError, match="已改变"):
        service.apply(caller(), saved.id)
    applied = service.apply(caller(), saved.id, request(), mode="prompts")
    assert applied.request.vibe is False and not applied.assets


def test_explicit_picture_choice_is_authorized_and_unsupported_model_does_not_drop_it(components):
    _, _, pictures, _, service = components
    asset = pictures.save_image(caller(), picture(), "vibe")
    saved = service.save(caller(), "plain", request())
    prepared = service.apply(caller(), saved.id, inputs=RecipeInputs(vibe=asset.id))
    assert prepared.request.vibe and prepared.vibe_data == picture()
    with pytest.raises(ValueError, match="模型不支持"):
        service.apply(caller(), saved.id, inputs=RecipeInputs(vibe=asset.id), explicit={"model": "nai5"})
    with pytest.raises(ValueError, match="图片输入"):
        service.apply(caller(), saved.id, explicit={"vibe": True})


def test_source_picture_cannot_be_silently_lost_or_guessed(components):
    _, _, pictures, _, service = components
    with pytest.raises(ValueError, match="明确选择"):
        service.save(caller(), "first", request(reference="a" * 64))
    asset = pictures.save_image(caller(), picture(), "image")
    saved = service.save(caller(), "first", request(reference="a" * 64), inputs=RecipeInputs(image=asset.id))
    assert saved.request.reference == "" and service.apply(caller(), saved.id).request.reference == asset.image_reference


def test_foreign_or_missing_picture_and_forged_caller_do_not_save(components):
    _, _, pictures, _, service = components
    asset = pictures.save_image(caller("bob"), picture(), "other")
    with pytest.raises(ValueError):
        service.save(caller(), "first", request(), inputs=RecipeInputs(image=asset.id))
    with pytest.raises(ValueError, match="来源"):
        service.save({"owner": caller().owner}, "first", request())
    assert service.page(caller())["total"] == 0


def test_forged_store_never_returns_another_users_recipe(components):
    _, _, pictures, _, _ = components
    foreign = CreationRecipe("plan", caller("bob").owner, "foreign", request())
    store = Mock()
    store.get_recipe.return_value = foreign
    store.resolve_recipe.return_value = foreign
    store.page_recipes.return_value = {"items": [foreign]}
    service = RecipeService(store, pictures)
    for action in [lambda: service.get(caller(), "plan"), lambda: service.resolve(caller(), "plan"), lambda: service.page(caller())]:
        with pytest.raises(ValueError, match="归属"):
            action()


@pytest.mark.parametrize("changes", [
    {"id": "../outside"}, {"owner": ""}, {"name": None}, {"name": " "}, {"favorite": 1},
    {"description": "x" * 4001}, {"tags": [None]}, {"tags": ["x" * 41]}, {"revision": True},
    {"created_at": 2**2000}, {"schema_version": True}, {"schema_version": 2}, {"seed_policy": []},
    {"request": {"model": "nai4", "prompt": "x", "owner": "mallory"}},
    {"request": {"model": "nai4", "prompt": "x", "reference": "a" * 64}},
    {"request": {"model": "nai4", "prompt": "x", "scale": 2**2000}},
    {"request": {"model": "nai5", "prompt": "x", "vibe": True}, "inputs": RecipeInputs(vibe="image")},
    {"request": {"model": "nai4", "prompt": "x", "vibe": True}},
    {"inputs": {"image": "first"}},
])
def test_invalid_recipe_values_raise_readable_error(changes):
    with pytest.raises(ValueError):
        replace(CreationRecipe("plan", caller().owner, "first", request()), **changes)


@pytest.mark.parametrize("inputs", [
    {"image": None}, {"image": "../other"}, {"director": "x"}, {"director": ["a"] * 2},
    {"director": [f"d{index}" for index in range(17)]},
    {"image": "a", "vibe": "b"}, {"vibe": [], "image": "a"},
])
def test_invalid_picture_sets_are_rejected(inputs):
    with pytest.raises(ValueError):
        RecipeInputs(**inputs)


@pytest.mark.parametrize("field", ["owner", "api_key", "base_url", "path"])
def test_record_parser_rejects_unrecognized_identity_and_connection_fields(field):
    record = recipe_record(CreationRecipe("plan", caller().owner, "first", request()))
    record[field] = "not allowed"
    with pytest.raises(ValueError):
        recipe_from_record(caller().owner, record)


def test_reference_count_mismatch_names_both_sides():
    with pytest.raises(ValueError) as caught:
        CreationRecipe(
            "plan", caller().owner, "people",
            request(director=(DirectorReference("a girl"),)),
            RecipeInputs(),
        )
    message = str(caught.value)
    assert "人物参考 1 条" in message
    assert "人物素材 0 条" in message
    assert "顺序" in message


@pytest.mark.parametrize("director", [
    [{"description": "character", "api_key": "not allowed"}],
    [{"description": None}], [{"strength": 2**2000}],
    [{"description": "character"}] * 17, {"description": "character"},
])
def test_snapshot_rejects_unknown_or_oversupplied_director_parameters(director):
    from kira_plugin_nai_studio.core.request_application import request_snapshot
    with pytest.raises(ValueError):
        request_snapshot({"model": "nai4", "prompt": "a tree", "director": director})


def test_director_details_survive_a_snapshot_and_a_recipe_roundtrip(components):
    _, _, pictures, store, service = components
    from kira_plugin_nai_studio.core.recipes import recipe_from_record, recipe_record
    from kira_plugin_nai_studio.core.request_application import request_snapshot
    details = (
        DirectorReference("a girl", 0.8, 0.6, kind="character", prefer_same_outfit=True, fidelity=0.25),
        DirectorReference("red hair", 2.5, 0.7, kind="style", prefer_same_outfit=False, fidelity=0.5),
    )
    snapshot = request_snapshot(asdict(request(model="nai5c", director=details)))
    assert snapshot.director == details
    first = pictures.save_image(caller(), picture(), "first image")
    second = pictures.save_image(caller(), picture(), "second image")
    saved = service.save(
        caller(), "director details", snapshot,
        inputs=RecipeInputs(director=(first.id, second.id)),
    )
    reloaded = store.get_recipe(caller().owner, saved.id)
    assert reloaded.request.director == details
    public = recipe_record(saved)
    assert recipe_from_record(caller().owner, json.loads(json.dumps(public))).request.director == details


@pytest.mark.parametrize("bad_data", [bytearray(b"data"), b"changed", None])
def test_substituted_picture_component_cannot_return_mutable_or_changed_bytes(components, bad_data):
    _, _, pictures, store, service = components
    asset = pictures.save_image(caller(), picture(), "image")
    saved = service.save(caller(), "first", request(), inputs=RecipeInputs(image=asset.id))
    fake = Mock()
    fake.read_image.return_value = asset, bad_data
    with pytest.raises(ValueError, match="内容"):
        RecipeService(store, fake).apply(caller(), saved.id)


@pytest.mark.parametrize("versions", [None, {}, (("missing", 1),), (("same", True),), (("same", 1), ("same", 1))])
def test_bad_asset_version_snapshot_does_not_leave_a_recipe(components, versions):
    _, _, _, store, _ = components
    candidate = CreationRecipe("plan", caller().owner, "first", request())
    with pytest.raises(ValueError):
        store.save_recipe(candidate, expected_revision=0, expected_assets=versions)
    assert store.get_recipe(caller().owner, "plan") is None


def test_partial_apply_keeps_authorized_current_picture_and_rejects_missing_ids(components):
    _, _, pictures, _, service = components
    asset = pictures.save_image(caller(), picture(), "image")
    saved = service.save(caller(), "first", request())
    base = request(vibe=True, vibe_strength=0.3)
    applied = service.apply(caller(), saved.id, base, mode="prompts", current_inputs=RecipeInputs(vibe=asset.id))
    assert applied.request.vibe and applied.request.vibe_strength == 0.3
    assert applied.input_source == "current_inputs" and applied.vibe_data == picture()
    with pytest.raises(ValueError, match="标记"):
        service.apply(caller(), saved.id, base, mode="prompts")


def test_corrupt_stored_identity_version_and_size_are_not_returned(components):
    images, _, _, _, service = components
    saved = service.save(caller(), "first", request())
    with images.connect() as db:
        db.execute("UPDATE creation_recipes SET data=json_set(data,'$.id','other') WHERE id=?", (saved.id,))
    with pytest.raises(ValueError, match="身份"):
        service.get(caller(), saved.id)
