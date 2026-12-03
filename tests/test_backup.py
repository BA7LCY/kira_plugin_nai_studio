"""备份回归只用合成图片与临时库，验证整包拒绝、归属和增量导入。"""

import hashlib
import io
import json
import stat
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier
from unittest.mock import Mock, patch

import pytest
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.asset_service import AssetService
from kira_plugin_nai_studio.core.assets import AssetInUse
from kira_plugin_nai_studio.core.backup_format import (
    DOCUMENT_NAME,
    BackupContents,
    BackupLimits,
    decode_backup,
    encode_backup_v2,
)
from kira_plugin_nai_studio.core.backup_repository import BackupRepository, BackupSnapshot
from kira_plugin_nai_studio.core.backup_service import BackupService
from kira_plugin_nai_studio.core.client import image_size, verify_image
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.recipe_repository import RecipeRepository
from kira_plugin_nai_studio.core.recipe_service import RecipeService
from kira_plugin_nai_studio.core.recipes import RecipeInputs
from kira_plugin_nai_studio.core.repository import Repository
from PIL import Image


def caller(user="alice"):
    return CallerIdentity("chat", user, "chat:gm:room")


def image_bytes(format="JPEG"):
    output = io.BytesIO()
    Image.new("RGB", (3, 4), (10, 20, 30)).save(output, format=format)
    return output.getvalue()


@pytest.fixture
def components(tmp_path):
    repo = Repository(tmp_path)
    assets = AssetRepository(repo.connect)
    pictures = AssetService(assets, repo, validate_image=verify_image, image_dimensions=image_size)
    recipes = RecipeRepository(repo.connect)
    recipe_service = RecipeService(recipes, pictures)
    store = BackupRepository(repo.connect, clock=lambda: 300.0)
    backups = BackupService(store, repo, validate_image=verify_image, image_dimensions=image_size)
    return repo, assets, pictures, recipes, recipe_service, store, backups


def seed(components, user="alice", *, duplicate=False):
    _, _, pictures, _, recipes, _, _ = components
    asset = pictures.save_image(caller(user), image_bytes(), "paint", identity="picture", tags=("风格",))
    plan = recipes.save(
        caller(user), "plan", ImageRequest("nai4c", "a tree", seed=42, negative_prompt="blur"),
        identity="recipe", inputs=RecipeInputs(image=asset.id), seed_policy="fixed")
    if duplicate:
        pictures.save_image(caller(user), image_bytes(), "copy", identity="alias")
    return asset, plan


def table_snapshot(repo, *, excluded=()):
    with repo.connect() as db:
        # FTS5 的 shadow 表（gallery_index_fts_data/_idx/_config 等）没有 rowid，
        # 备份也不包含检索索引，快照只比用户数据表。
        tables = [name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                  if name not in excluded and not name.startswith("gallery_index_fts")]
        return {name: db.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall() for name in tables}


def files(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {item.filename: archive.read(item) for item in archive.infolist()}


def package(entries, *, compression=zipfile.ZIP_STORED):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=compression) as archive:
        for name, value in entries:
            archive.writestr(name, value)
    return output.getvalue()


def modify(data, change):
    entries = files(data)
    document = json.loads(entries[DOCUMENT_NAME])
    change(document)
    entries[DOCUMENT_NAME] = json.dumps(document, ensure_ascii=False).encode()
    return package(entries.items())


def test_export_is_deterministic_deduplicated_and_contains_no_private_runtime(components):
    repo, _, _, _, _, _, backups = components
    asset, plan = seed(components, duplicate=True)
    repo.save_state(caller().owner, {"private_runtime_marker": "not exported"})
    repo.save_provider_stat("synthetic", {"private_runtime_marker": "not exported"})
    before = table_snapshot(repo)
    data = backups.export(caller())
    assert data == backups.export(caller())
    entries = files(data)
    assert set(entries) == {DOCUMENT_NAME, f"images/{asset.image_digest}.bin"}
    assert entries[f"images/{asset.image_digest}.bin"] == image_bytes()
    text = entries[DOCUMENT_NAME].decode()
    assert "owner" not in text and "image_reference" not in text and "private_runtime_marker" not in text
    assert str(repo.root) not in text and '"reference"' not in text
    decoded = decode_backup(caller().owner, data)
    expected_request = asdict(plan.request)
    expected_request.pop("reference")
    assert json.loads(text)["sections"]["recipes"][0]["request"] == json.loads(json.dumps(expected_request))
    assert len(decoded.assets) == 2 and decoded.recipes == (plan,)
    assert decoded.assets[0][1] is decoded.assets[1][1]
    assert table_snapshot(repo) == before


def test_file_export_matches_compatibility_bytes_and_validates_entire_upload(components):
    repo, _, pictures, _, _, _, backups = components
    seed(components)
    pictures.save_image(caller(), image_bytes("PNG"), "另一个原图", identity="second")
    with io.BytesIO() as target:
        size = backups.export_to(caller(), target)
        data = target.getvalue()
    assert len(data) == size and data == backups.export(caller())
    entries = files(data)
    paths = [name for name in entries if name != DOCUMENT_NAME]
    assert len(paths) == 2
    bad = paths[-1]
    entries[bad] = bytes(len(entries[bad]))
    before = table_snapshot(repo)
    with io.BytesIO(package(entries.items())) as source, pytest.raises(ValueError, match="摘要"):
        backups.import_file(caller("bob"), source)
    assert table_snapshot(repo) == before
    with io.BytesIO(data) as source:
        assert backups.import_file(caller("bob"), source).record()["assets"] == 2


def test_cross_user_import_rebases_ids_links_and_preserves_old_tables(components):
    repo, assets, pictures, recipes, _, _, backups = components
    asset, plan = seed(components)
    data = backups.export(caller())
    seed(components, "bob")
    old_asset = pictures.get_asset(caller("bob"), "picture")
    old_plan = recipes.get_recipe(caller("bob").owner, "recipe")
    excluded = ("image_assets", "creation_recipes", "asset_links", "recipe_generations")
    unchanged = table_snapshot(repo, excluded=excluded)
    generations = set(table_snapshot(repo)["recipe_generations"])
    outcome = backups.import_archive(caller("bob"), data)
    record = outcome.record()
    assert record["assets"] == record["recipes"] == 1
    new_asset_id, new_plan_id = record["asset_ids"]["picture"], record["recipe_ids"]["recipe"]
    assert new_asset_id != "picture" and new_plan_id != "recipe"
    imported_asset = pictures.get_asset(caller("bob"), new_asset_id)
    imported_plan = recipes.get_recipe(caller("bob").owner, new_plan_id)
    assert imported_asset.name == "paint (2)" and imported_plan.name == "plan (2)"
    assert imported_asset.revision == imported_plan.revision == 1
    assert imported_asset.created_at == imported_plan.created_at == 300
    assert imported_plan.inputs.image == new_asset_id and imported_plan.request == plan.request
    assert pictures.read_image(caller("bob"), new_asset_id)[1] == image_bytes()
    assert imported_asset.image_reference != asset.image_reference
    assert pictures.get_asset(caller("bob"), "picture") == old_asset
    assert recipes.get_recipe(caller("bob").owner, "recipe") == old_plan
    assert table_snapshot(repo, excluded=excluded) == unchanged
    assert set(table_snapshot(repo)["recipe_generations"]) == generations | {
        (caller("bob").owner, new_plan_id, 1)
    }
    with pytest.raises(AssetInUse):
        assets.delete_asset(caller("bob").owner, new_asset_id, expected_revision=1)


def test_first_import_keeps_ids_but_does_not_share_ownership(components):
    _, _, pictures, recipes, _, _, backups = components
    asset, _ = seed(components)
    outcome = backups.import_archive(caller("bob"), backups.export(caller()))
    assert outcome.record()["asset_ids"] == {"picture": "picture"}
    assert outcome.record()["recipe_ids"] == {"recipe": "recipe"}
    assert pictures.get_asset(caller(), "picture") == asset
    assert pictures.get_asset(caller("bob"), "picture").owner == caller("bob").owner
    assert recipes.get_recipe(caller("mallory").owner, "recipe") is None


def test_import_reuses_existing_bytes_without_rewriting_the_file(components):
    repo, _, _, _, _, _, backups = components
    asset, _ = seed(components)
    path = repo.reference_path(asset.image_reference)
    before = path.stat().st_mtime_ns
    backups.import_archive(caller(), backups.export(caller()))
    assert path.read_bytes() == image_bytes() and path.stat().st_mtime_ns == before


def test_same_picture_aliases_validate_once(components):
    repo, _, _, _, _, store, _ = components
    seed(components, duplicate=True)
    validate = Mock(wraps=verify_image)
    service = BackupService(store, repo, validate_image=validate, image_dimensions=image_size)
    payload = service.export(caller())
    assert validate.call_count == 1
    validate.reset_mock()
    service.import_archive(caller("bob"), payload)
    assert validate.call_count == 1


@pytest.mark.parametrize("change", [
    lambda doc: doc.update(version=True),
    lambda doc: (doc.update(doc.pop("sections")), doc.update(version=1)),
    lambda doc: doc.update(kind="other"),
    lambda doc: doc.update(owner="mallory"),
    lambda doc: doc.update(config={}),
    lambda doc: doc["sections"].update(assets={}),
    lambda doc: doc["sections"]["assets"][0].update(owner="mallory"),
    lambda doc: doc["sections"]["assets"][0].update(image_reference="a" * 64),
    lambda doc: doc["sections"]["assets"][0].update(image_digest="e" * 64),
    lambda doc: doc["sections"]["assets"][0].update(byte_size=1),
    lambda doc: doc["sections"]["assets"][0].update(blob="../image.bin"),
    lambda doc: doc["sections"]["assets"].append(doc["sections"]["assets"][0].copy()),
    lambda doc: doc["sections"]["recipes"].append(doc["sections"]["recipes"][0].copy()),
    lambda doc: doc["sections"]["recipes"][0].update(owner="mallory"),
    lambda doc: doc["sections"]["recipes"][0]["request"].update(reference="e" * 64),
    lambda doc: doc["sections"]["recipes"][0]["request"].update(api_key="not a credential"),
    lambda doc: doc["sections"]["recipes"][0]["inputs"].update(image="missing"),
])
def test_bad_manifest_is_rejected_before_any_write(components, change):
    repo, _, _, _, _, _, backups = components
    seed(components)
    data = modify(backups.export(caller()), change)
    before = table_snapshot(repo)
    writer = Mock(wraps=repo.reference)
    with patch.object(repo, "reference", writer), pytest.raises(ValueError):
        backups.import_archive(caller("bob"), data)
    writer.assert_not_called()
    assert table_snapshot(repo) == before


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/outside", "images\\bad", "extra.json", "folder/"])
def test_archive_paths_and_unknown_files_are_rejected(components, name):
    *_, backups = components
    seed(components)
    data = backups.export(caller())
    entries = files(data)
    entries[name] = b"unused"
    with pytest.raises(ValueError):
        backups.import_archive(caller("bob"), package(entries.items()))


def test_duplicate_zip_members_and_symlinks_are_rejected(components):
    *_, backups = components
    seed(components)
    entries = files(backups.export(caller()))
    with pytest.warns(UserWarning), pytest.raises(ValueError):
        decode_backup(caller().owner, package([*entries.items(), (DOCUMENT_NAME, entries[DOCUMENT_NAME])]))
    path = next(name for name in entries if name != DOCUMENT_NAME)
    link = zipfile.ZipInfo(path)
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(ValueError):
        decode_backup(caller().owner, package([(DOCUMENT_NAME, entries[DOCUMENT_NAME]), (link, entries[path])]))


@pytest.mark.parametrize("raw", [b'[]', b'{"kind":1,"kind":2}', b'{"version":NaN}', b'{', b'\xff'])
def test_bad_json_does_not_escape_as_internal_error(raw):
    with pytest.raises(ValueError):
        decode_backup(caller().owner, package([(DOCUMENT_NAME, raw)]))


def test_missing_image_and_crc_corruption_are_rejected(components):
    *_, backups = components
    asset, _ = seed(components)
    data = backups.export(caller())
    with pytest.raises(ValueError):
        decode_backup(caller().owner, package([(DOCUMENT_NAME, files(data)[DOCUMENT_NAME])]))
    damaged = bytearray(data)
    position = damaged.index(image_bytes())
    damaged[position] ^= 1
    with pytest.raises(ValueError):
        decode_backup(caller().owner, bytes(damaged))
    assert asset.image_digest == hashlib.sha256(image_bytes()).hexdigest()


@pytest.mark.parametrize("limit", ["archive_bytes", "total_bytes", "document_bytes", "entries"])
def test_capacity_limits_are_enforced(components, limit):
    *_, backups = components
    seed(components)
    data = backups.export(caller())
    limits = replace(BackupLimits(), **{limit: 1})
    with pytest.raises(ValueError):
        decode_backup(caller().owner, data, limits=limits)


def test_compression_bomb_is_rejected_before_reading_metadata():
    compressed = package([(DOCUMENT_NAME, b"0" * 500000)], compression=zipfile.ZIP_DEFLATED)
    with pytest.raises(ValueError, match="比例"):
        decode_backup(caller().owner, compressed)


def test_image_dimensions_are_verified_before_import(components):
    repo, _, _, _, _, _, backups = components
    seed(components)
    payload = modify(backups.export(caller()), lambda doc: doc["sections"]["assets"][0].update(width=5))
    writer = Mock(wraps=repo.reference)
    with patch.object(repo, "reference", writer), pytest.raises(ValueError, match="尺寸"):
        backups.import_archive(caller("bob"), payload)
    writer.assert_not_called()


def test_capacity_failure_does_not_write_images_or_records(components):
    repo, _, _, _, _, _, backups = components
    seed(components)
    payload = backups.export(caller())
    limited = BackupRepository(repo.connect, max_document_bytes=1)
    service = BackupService(limited, repo, validate_image=verify_image, image_dimensions=image_size)
    before = table_snapshot(repo)
    writer = Mock(wraps=repo.reference)
    with patch.object(repo, "reference", writer), pytest.raises(ValueError, match="容量"):
        service.import_archive(caller("bob"), payload)
    writer.assert_not_called()
    assert table_snapshot(repo) == before


def test_failure_after_insert_rolls_back_all_database_rows(components):
    repo, _, _, _, _, _, backups = components
    seed(components)
    payload = backups.export(caller())
    before = table_snapshot(repo)
    with patch.object(RecipeRepository, "_replace_inputs", side_effect=ValueError("合成关联失败")), pytest.raises(ValueError):
        backups.import_archive(caller("bob"), payload)
    assert table_snapshot(repo) == before


def test_corrupt_existing_file_is_not_overwritten(components):
    repo, _, _, _, _, _, backups = components
    asset, _ = seed(components)
    payload = backups.export(caller())
    path = repo.reference_path(asset.image_reference)
    path.write_bytes(b"synthetic corruption")
    before = table_snapshot(repo)
    with pytest.raises(ValueError, match="不会覆盖"):
        backups.import_archive(caller(), payload)
    assert path.read_bytes() == b"synthetic corruption" and table_snapshot(repo) == before


def test_concurrent_imports_allocate_distinct_ids_and_links(components):
    _, assets, _, recipes, _, _, backups = components
    seed(components)
    payload = backups.export(caller())
    ready = Barrier(2)

    def perform():
        ready.wait(timeout=5)
        return backups.import_archive(caller("bob"), payload).record()

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(lambda _: perform(), range(2)))
    assert len({outcome["asset_ids"]["picture"] for outcome in outcomes}) == 2
    assert len({outcome["recipe_ids"]["recipe"] for outcome in outcomes}) == 2
    for outcome in outcomes:
        identity = outcome["recipe_ids"]["recipe"]
        image = outcome["asset_ids"]["picture"]
        assert recipes.get_recipe(caller("bob").owner, identity).inputs.image == image
        assert assets.asset_uses(caller("bob").owner, image)[0].source_id == identity


def test_invalid_callers_and_bad_store_snapshots_are_rejected(components):
    repo, _, _, _, _, store, backups = components
    with pytest.raises(ValueError, match="来源"):
        backups.export({"owner": caller().owner})
    with pytest.raises(ValueError, match="来源"):
        backups.import_archive({"owner": caller().owner}, b"PK")
    with patch.object(store, "snapshot", return_value=BackupSnapshot([], ())):
        with pytest.raises(ValueError, match="快照"):
            backups.export(caller())
    asset, _ = seed(components)
    with patch.object(store, "snapshot", return_value=BackupSnapshot((replace(asset, owner=caller("bob").owner),), ())):
        with pytest.raises(ValueError, match="归属"):
            backups.export(caller())
    assert repo.root.is_dir()


def test_empty_backup_roundtrip_does_not_create_records(components):
    repo, _, _, _, _, _, backups = components
    before = table_snapshot(repo)
    result = backups.import_archive(caller(), backups.export(caller()))
    assert result.record() == {"assets": 0, "recipes": 0, "asset_ids": {}, "recipe_ids": {}}
    assert table_snapshot(repo) == before


def test_encoding_rejects_wrong_reference_and_output_capacity(components):
    *_, backups = components
    seed(components)
    contents = decode_backup(caller().owner, backups.export(caller()))
    asset, data = contents.assets[0]
    malformed = BackupContents(((replace(asset, image_reference="a" * 64), data),), contents.recipes)
    with pytest.raises(ValueError, match="归属"):
        encode_backup_v2(caller().owner, malformed)
    with pytest.raises(ValueError, match="大小"):
        encode_backup_v2(caller().owner, contents, limits=replace(BackupLimits(), archive_bytes=1))


@pytest.mark.parametrize("kind", ["image", "vibe", "director"])
def test_import_preserves_image_usage_and_director_order(components, kind):
    from kira_plugin_nai_studio.core.domain import DirectorReference
    _, _, pictures, recipes, service, _, backups = components
    asset, _ = seed(components)
    request = ImageRequest("nai4c", "a tree", seed=42)
    inputs = RecipeInputs(image=asset.id)
    if kind == "vibe":
        request = replace(request, vibe=True)
        inputs = RecipeInputs(vibe=asset.id)
    elif kind == "director":
        second = pictures.save_image(caller(), image_bytes("PNG"), "second", identity="second")
        request = replace(request, director=(
            DirectorReference("first", 0.9, 0.5, kind="character", prefer_same_outfit=True, fidelity=0.25),
            DirectorReference("second", 1.5, 0.8, kind="style", fidelity=0.75),
        ))
        inputs = RecipeInputs(director=(second.id, asset.id))
    saved = service.save(caller(), "plan", request, identity="recipe", expected_revision=1, inputs=inputs, seed_policy="fixed")
    result = backups.import_archive(caller("bob"), backups.export(caller())).record()
    imported = recipes.get_recipe(caller("bob").owner, result["recipe_ids"]["recipe"])
    assert imported.request == saved.request
    assert imported.inputs == inputs


def test_id_allocation_failure_is_atomic_before_file_writes(components):
    repo, _, _, _, _, _, backups = components
    seed(components)
    payload = backups.export(caller())
    store = BackupRepository(repo.connect, identity_factory=lambda: "picture")
    service = BackupService(store, repo, validate_image=verify_image, image_dimensions=image_size)
    before = table_snapshot(repo)
    writer = Mock(wraps=repo.reference)
    with patch.object(repo, "reference", writer), pytest.raises(ValueError, match="编号"):
        service.import_archive(caller(), payload)
    writer.assert_not_called()
    assert table_snapshot(repo) == before


def test_deflated_regular_backup_is_accepted_but_other_methods_are_not(components):
    *_, backups = components
    seed(components)
    entries = files(backups.export(caller()))
    accepted = package(entries.items(), compression=zipfile.ZIP_DEFLATED)
    assert decode_backup(caller().owner, accepted).recipes
    for method in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
        with pytest.raises(ValueError, match="类型"):
            decode_backup(caller().owner, package(entries.items(), compression=method))


def test_long_colliding_names_still_fit_the_limit(components):
    _, _, pictures, _, service, _, backups = components
    asset = pictures.save_image(caller(), image_bytes(), "画" * 120, identity="picture")
    service.save(caller(), "名" * 120, ImageRequest("nai4", "a tree"), identity="recipe", inputs=RecipeInputs(image=asset.id))
    backups.import_archive(caller(), backups.export(caller()))
    names = [item.name for item in backups.store.snapshot(caller().owner).recipes]
    assert len(names) == 2 and all(len(name) == 120 for name in names)
    assert any(name.endswith(" (2)") for name in names)


@pytest.mark.parametrize("value", [False, 0, -1, None, 1.2])
def test_backup_limit_values_must_be_positive_integers(value):
    with pytest.raises(ValueError):
        BackupLimits(entries=value)
