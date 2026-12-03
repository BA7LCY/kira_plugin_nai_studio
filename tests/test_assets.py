"""素材存储回归使用临时数据库和合成图片，不读真实用户资料。"""

import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.asset_service import AssetService
from kira_plugin_nai_studio.core.assets import AssetInUse, CreationConflict, ImageAsset
from kira_plugin_nai_studio.core.client import image_size, verify_image
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.services import Services
from PIL import Image


def picture(format="PNG"):
    stream = io.BytesIO()
    Image.new("RGB", (2, 3), (10, 20, 30)).save(stream, format=format)
    return stream.getvalue()


def caller(user="alice"):
    return CallerIdentity("chat", user, "chat:gm:room")


@pytest.fixture
def components(tmp_path):
    images = Repository(tmp_path)
    store = AssetRepository(images.connect, clock=lambda: 100.0)
    service = AssetService(store, images, validate_image=verify_image, image_dimensions=image_size,
                           identity_factory=lambda: "first")
    return images, store, service


def test_save_keeps_original_bytes_and_existing_image_pipeline(components):
    images, store, service = components
    data = picture("JPEG")
    asset = service.save_image(caller(), data, "  人物一  ", tags=["人物", "人物"])
    assert asset.name == "人物一" and asset.tags == ("人物",)
    assert asset.revision == 1 and asset.created_at == 100.0
    assert asset.owner == caller().owner
    assert asset.image_digest == hashlib.sha256(data).hexdigest()
    assert images.reference_path(asset.image_reference).read_bytes() == data
    assert service.read_image(caller(), asset.id) == (asset, data)
    assert store.get_asset(caller().owner, asset.id) == asset
    assert service.list_assets(caller(), query="人物") == [asset]


def test_owners_can_have_same_name_and_id_but_cannot_read_each_other(components):
    _, store, service = components
    first = service.save_image(caller(), picture(), "same")
    second = service.save_image(caller("bob"), picture(), "same")
    assert first.id == second.id and first.image_reference != second.image_reference
    assert store.list_assets(caller().owner) == [first]
    assert store.list_assets(caller("bob").owner) == [second]
    assert service.delete_asset(caller("mallory"), first.id, expected_revision=1) is False
    with pytest.raises(ValueError, match="不属于"):
        service.get_asset(caller("mallory"), first.id)


def test_stale_save_delete_and_duplicate_name_do_not_overwrite(components):
    _, store, service = components
    first = service.save_image(caller(), picture(), "Alpha")
    with pytest.raises(CreationConflict):
        service.update_metadata(caller(), first.id, expected_revision=0, name="changed")
    second = service.save_image(caller(), picture(), "Beta", identity="second")
    with pytest.raises(ValueError, match="同名"):
        store.save_asset(replace(second, name="ALPHA"), expected_revision=1)
    assert store.get_asset(caller().owner, second.id) == second
    changed = service.update_metadata(caller(), first.id, expected_revision=1, favorite=True, mode="vibe")
    assert changed.revision == 2 and changed.created_at == first.created_at
    with pytest.raises(CreationConflict):
        service.delete_asset(caller(), first.id, expected_revision=1)
    assert service.get_asset(caller(), first.id) == changed


def test_concurrent_edits_have_only_one_winner(components):
    _, store, service = components
    asset = service.save_image(caller(), picture(), "first")
    barrier = Barrier(2)

    def update(name):
        barrier.wait(timeout=5)
        try:
            return store.save_asset(replace(asset, name=name), expected_revision=1)
        except CreationConflict:
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(update, ["left", "right"]))
    assert sum(result is not None for result in results) == 1
    assert store.get_asset(caller().owner, asset.id).revision == 2


def test_links_validate_all_before_replacing_and_protect_delete(components):
    _, store, service = components
    asset = service.save_image(caller(), picture(), "first")
    store.replace_links(caller().owner, "recipe", "plan", [asset.id, asset.id])
    assert len(store.asset_uses(caller().owner, asset.id)) == 1
    with pytest.raises(ValueError, match="不属于"):
        store.replace_links(caller().owner, "recipe", "plan", ["missing"])
    with pytest.raises(AssetInUse):
        service.delete_asset(caller(), asset.id, expected_revision=1)
    store.replace_links(caller().owner, "recipe", "plan", [])
    assert service.delete_asset(caller(), asset.id, expected_revision=1)


@pytest.mark.parametrize("field", ["reference", "vibe", "director", "request", "source-image", "source-vibe",
                                   "source-parameters", "source-director"])
def test_existing_job_pictures_protect_named_asset_deletion(components, field):
    images, store, service = components
    asset = service.save_image(caller(), picture(), "first")
    payload = {"owner": caller().owner}
    if field == "request":
        payload[field] = {"reference": asset.image_reference}
    elif field.startswith("source-"):
        kind = field.removeprefix("source-")
        payload["source_images"] = {kind: [asset.image_reference] if kind == "director" else asset.image_reference}
    else:
        payload[field] = [asset.image_reference] if field == "director" else asset.image_reference
    job = images.enqueue([payload])[0]
    with pytest.raises(AssetInUse):
        service.delete_asset(caller(), asset.id, expected_revision=1)
    with pytest.raises(AssetInUse):
        store.save_asset(replace(asset, image_reference="b" * 64), expected_revision=1)
    assert store.get_asset(caller().owner, asset.id) == asset
    assert images.delete_tasks([job["id"]], owner=caller().owner) == [job["id"]]
    assert service.delete_asset(caller(), asset.id, expected_revision=1)


def test_named_asset_survives_old_orphan_sweep_and_restart(components):
    images, _, service = components
    asset = service.save_image(caller(), picture(), "first")
    assert images.purge_orphan_references(0) == 0
    restarted = Repository(images.root)
    loaded = AssetRepository(restarted.connect).get_asset(caller().owner, asset.id)
    assert loaded == asset
    assert restarted.purge_orphan_references(0) == 0
    assert service.delete_asset(caller(), asset.id, expected_revision=1)
    assert images.reference_path(asset.image_reference).is_file()
    assert images.purge_orphan_references(0) == 1


def test_bad_picture_and_forged_caller_never_write(components):
    images, store, service = components
    with pytest.raises(ValueError):
        service.save_image(caller(), b"not a picture", "bad")
    with pytest.raises(ValueError, match="来源"):
        service.save_image({"owner": caller().owner}, picture(), "bad")
    assert not list(images.root.joinpath("references").iterdir())
    assert store.list_assets(caller().owner) == []


def test_changed_original_and_forbidden_metadata_fields_are_rejected(components):
    images, _, service = components
    asset = service.save_image(caller(), picture(), "first")
    with pytest.raises(ValueError, match="身份"):
        service.update_metadata(caller(), asset.id, expected_revision=1, owner=caller("bob").owner)
    images.write(images.reference_path(asset.image_reference), b"changed")
    with pytest.raises(ValueError, match="已改变"):
        service.read_image(caller(), asset.id)


@pytest.mark.parametrize("changes", [
    {"name": None}, {"owner": ""}, {"id": "../outside"}, {"favorite": 1},
    {"byte_size": True}, {"byte_size": 25 * 1024 * 1024}, {"width": 0},
    {"width": 6000, "height": 5000}, {"tags": [None]}, {"mode": []},
    {"image_digest": "x" * 64}, {"revision": True}, {"created_at": float("nan")},
    {"created_at": 2**2000},
])
def test_bad_records_raise_readable_value_error(components, changes):
    _, _, service = components
    asset = service.save_image(caller(), picture(), "first")
    with pytest.raises(ValueError):
        replace(asset, **changes)


def test_used_asset_picture_cannot_change_but_metadata_can(components):
    _, store, service = components
    asset = service.save_image(caller(), picture(), "first")
    store.replace_links(caller().owner, "recipe", "plan", [asset.id])
    with pytest.raises(AssetInUse, match="更换"):
        store.save_asset(replace(asset, image_reference="a" * 64), expected_revision=1)
    assert service.update_metadata(caller(), asset.id, expected_revision=1, name="renamed").revision == 2


def test_bad_creation_revision_is_rejected_before_writing(components):
    images, _, service = components
    for revision in [True, 1]:
        with pytest.raises(ValueError):
            service.save_image(caller(), picture(), "first", expected_revision=revision)
    assert not list(images.root.joinpath("references").iterdir())


def test_corrupt_stored_owner_never_returns_another_users_record(components):
    images, store, service = components
    asset = service.save_image(caller(), picture(), "first")
    with images.connect() as db:
        db.execute("UPDATE image_assets SET data=json_set(data,'$.owner','another') WHERE id=?", (asset.id,))
    with pytest.raises(ValueError, match="归属"):
        store.get_asset(caller().owner, asset.id)


def test_factory_group_contains_replaceable_asset_components():
    factories = Services()
    assert factories.assets is AssetRepository and factories.asset_service is AssetService
    assert isinstance(ImageAsset.__dataclass_fields__, dict)
