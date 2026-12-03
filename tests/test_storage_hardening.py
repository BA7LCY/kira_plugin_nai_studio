"""仓储补强回归只用合成图片、独占数据库及受控文件操作。"""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch
from zipfile import ZipFile, is_zipfile

import pytest
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.asset_service import AssetService, validate_original_image
from kira_plugin_nai_studio.core.assets import CreationConflict, ImageAsset
from kira_plugin_nai_studio.core.client import image_size, thumbnail_bytes, verify_image
from kira_plugin_nai_studio.core.domain import ACTIVE, ImageRequest, Preset
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.recipe_repository import RecipeRepository
from kira_plugin_nai_studio.core.recipe_service import RecipeService
from kira_plugin_nai_studio.core.repository import Repository, normalize_image_metadata
from PIL import Image, PngImagePlugin


def picture(format="PNG", *, color=(10, 20, 30), size=(900, 700)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format)
    return buffer.getvalue()


def caller(user="alice"):
    return CallerIdentity("chat", user, "chat:gm:room")


def components(root):
    images = Repository(root)
    assets = AssetRepository(images.connect, clock=lambda: 100.0)
    service = AssetService(assets, images, validate_image=verify_image,
                           image_dimensions=image_size)
    return images, assets, service


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP"])
def test_original_bytes_and_thumbnail_namespaces(tmp_path, format):
    repo = Repository(tmp_path)
    data = picture(format)
    original = repo.write_image("image", data)
    thumbnail = repo.image_thumbnail_path("image")
    assert original.parent == tmp_path / "images" / "originals"
    assert thumbnail.parent == tmp_path / "previews"
    assert original != thumbnail
    repo.write(thumbnail, thumbnail_bytes(data))
    assert thumbnail.is_file()
    assert original.read_bytes() == data
    assert Image.open(thumbnail).size == (480, 373)
    assert Repository(tmp_path).image_path("image") == original


def test_legacy_directory_files_are_not_read_migrated_or_purged(tmp_path):
    repo = Repository(tmp_path)
    job = repo.enqueue([{"owner": "alice", "request": {"prompt": "synthetic"}}])[0]
    digest = repo._job_digest(job["id"])
    legacy = tmp_path / "images" / (digest + ".webp")
    known = tmp_path / "images" / (digest + ".png")
    orphan = tmp_path / "images" / ("0" * 64 + ".png")
    saved = {legacy: picture("WEBP", size=(480, 373)), known: picture(), orphan: picture()}
    for path, data in saved.items():
        path.write_bytes(data)
    assert repo.image_path(job["id"]).parent == tmp_path / "images" / "originals"
    assert not repo.image_path(job["id"]).is_file()
    assert repo.gallery()["total"] == 0
    assert repo.purge_orphan_images() == 0
    assert all(path.read_bytes() == data for path, data in saved.items())
    current = repo.write_image(job["id"], picture("JPEG"))
    assert repo.image_path(job["id"]) == current
    assert current.parent == tmp_path / "images" / "originals"
    assert repo.gallery()["total"] == 1
    assert all(path.read_bytes() == data for path, data in saved.items())


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP"])
def test_assets_keep_three_raw_formats_and_shared_digest(tmp_path, format):
    repo, store, service = components(tmp_path)
    data = picture(format)
    first = service.save_image(caller(), data, "first")
    second = service.save_image(caller(), data, "second")
    assert first.image_reference == second.image_reference
    assert service.read_image(caller(), first.id) == (first, data)
    assert repo.reference_path(first.image_reference).read_bytes() == data
    assert len(store.list_assets(caller().owner)) == 2
    assert len(list((tmp_path / "references").iterdir())) == 1


def test_zip_and_normalized_or_missing_validator_result_are_rejected(tmp_path):
    repo, store, service = components(tmp_path)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("image.png", picture())
    container = buffer.getvalue()
    with pytest.raises(ValueError, match="独立"):
        service.save_image(caller(), container, "bad")
    for prefix in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        with pytest.raises(ValueError, match="独立"):
            validate_original_image(prefix + b"test", lambda data: data)
    for result in (None, b"different"):
        with pytest.raises(ValueError, match="独立"):
            validate_original_image(picture(), lambda data: result)
    assert store.list_assets(caller().owner) == []
    assert list((repo.root / "references").iterdir()) == []


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP"])
def test_image_prefix_with_archive_tail_is_not_a_single_original(tmp_path, format):
    repo, store, service = components(tmp_path)
    buffer = io.BytesIO()
    inner = picture(size=(64, 48))
    with ZipFile(buffer, "w") as archive:
        archive.writestr("nested/image.png", inner)
    data = picture(format) + buffer.getvalue()
    with Image.open(io.BytesIO(data)) as opened:
        opened.load()
        assert opened.format == format
    assert is_zipfile(io.BytesIO(data))
    with ZipFile(io.BytesIO(data)) as archive:
        assert archive.read("nested/image.png") == inner
    assert verify_image(data) == data
    with pytest.raises(ValueError, match="独立"):
        service.save_image(caller(), data, "not-single")
    assert store.list_assets(caller().owner) == []
    assert list((repo.root / "references").iterdir()) == []
    identity = repo.reference(caller().owner, data)
    asset = ImageAsset("old-tail", caller().owner, "old-tail", identity,
                       hashlib.sha256(data).hexdigest(), len(data), 900, 700)
    saved = store.save_asset(asset, expected_revision=0)
    with pytest.raises(ValueError, match="独立"):
        service.read_image(caller(), saved.id)
    assert repo.reference_path(identity).read_bytes() == data
    assert store.get_asset(caller().owner, saved.id) == saved


def test_legacy_zip_asset_is_rejected_on_read_even_with_matching_digest(tmp_path):
    repo, store, service = components(tmp_path)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("image.png", picture())
    data = buffer.getvalue()
    owner = caller().owner
    identity = repo.reference(owner, data)
    asset = ImageAsset("legacy", owner, "legacy", identity, hashlib.sha256(data).hexdigest(),
                       len(data), 900, 700)
    stored = store.save_asset(asset, expected_revision=0)
    with pytest.raises(ValueError, match="独立"):
        service.read_image(caller(), stored.id)
    assert repo.reference_path(identity).read_bytes() == data


def test_common_rejections_do_not_write_and_failed_save_keeps_shared_digest(tmp_path, monkeypatch):
    repo, store, service = components(tmp_path)
    first = service.save_image(caller(), picture(), "Same")
    write = Mock(wraps=repo.reference)
    monkeypatch.setattr(repo, "reference", write)
    for index in range(4):
        with pytest.raises(ValueError, match="同名"):
            service.save_image(caller(), picture(color=(index, 0, 0)), "SAME")
    with pytest.raises(CreationConflict):
        service.save_image(caller(), picture(), "rename", identity=first.id, expected_revision=0)
    assert write.call_count == 0
    assert len(list((tmp_path / "references").iterdir())) == 1
    assert service.read_image(caller(), first.id)[1] == picture()
    assert store.list_assets(caller().owner) == [first]


def test_asset_persist_callback_uses_transaction_and_never_runs_on_conflict(tmp_path):
    repo, store, service = components(tmp_path)
    first = service.save_image(caller(), picture(), "same")
    persist = Mock()
    with pytest.raises(ValueError, match="同名"):
        store.save_asset(replace(first, id="other", name="SAME"), expected_revision=0,
                         persist_image=persist)
    with pytest.raises(CreationConflict):
        store.save_asset(first, expected_revision=0, persist_image=persist)
    persist.assert_not_called()
    seen = []

    def persist_image(db):
        assert db.in_transaction
        seen.append(db)
        assert repo.reference(first.owner, picture(), transaction=db) == first.image_reference

    saved = store.save_asset(replace(first, id="other", name="other"), expected_revision=0,
                             persist_image=persist_image)
    assert saved.revision == 1 and len(seen) == 1


def test_recipe_recreation_keeps_generation_across_restart_and_owner(tmp_path):
    repo, _, service = components(tmp_path)
    store = RecipeRepository(repo.connect)
    recipes = RecipeService(store, service, identity_factory=lambda: "plan")
    first = recipes.save(caller(), "first", ImageRequest("nai4c", "a tree"))
    assert first.revision == 1
    assert store.delete_recipe(first.owner, first.id, expected_revision=1)
    restarted = RecipeRepository(Repository(tmp_path).connect)
    created = restarted.save_recipe(replace(first, name="new"), expected_revision=0)
    assert created.revision == 2
    with pytest.raises(CreationConflict):
        restarted.save_recipe(replace(first, name="stale"), expected_revision=1)
    with pytest.raises(CreationConflict):
        restarted.delete_recipe(first.owner, first.id, expected_revision=1)
    other = restarted.save_recipe(replace(first, owner=caller("bob").owner), expected_revision=0)
    assert other.revision == 1
    assert restarted.get_recipe(first.owner, first.id) == created


def test_gc_write_lock_orders_stat_unlink_before_new_registration(tmp_path, monkeypatch):
    repo, store, service = components(tmp_path)
    data = picture()
    identity = repo.reference(caller().owner, data)
    target = repo.reference_path(identity)
    stat_reached, release_stat, started = Event(), Event(), Event()
    original_stat, original_unlink = Path.stat, Path.unlink
    original_save, original_reference = store.save_asset, repo.reference
    attempts = []

    def enter_save(*args, **kwargs):
        started.set()
        return original_save(*args, **kwargs)

    def reference(*args, **kwargs):
        result = original_reference(*args, **kwargs)
        attempts.append("rewritten")
        return result

    def stat(path, *args, **kwargs):
        result = original_stat(path, *args, **kwargs)
        if path == target and not stat_reached.is_set():
            stat_reached.set()
            assert release_stat.wait(5)
        return result

    def unlink(path, *args, **kwargs):
        if path == target:
            attempts.append("old-unlink")
            return None
        return original_unlink(path, *args, **kwargs)

    def save():
        result = service.save_image(caller(), data, "registered")
        attempts.append("registered")
        return result

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(store, "save_asset", enter_save)
    monkeypatch.setattr(repo, "reference", reference)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sweep = pool.submit(repo.purge_orphan_references)
        assert stat_reached.wait(5)
        saving = pool.submit(save)
        assert started.wait(5)
        assert "rewritten" not in attempts
        release_stat.set()
        assert sweep.result(timeout=5) == 1
        stored = saving.result(timeout=5)
    assert attempts == ["old-unlink", "rewritten", "registered"]
    assert target.read_bytes() == data
    assert service.read_image(caller(), stored.id)[1] == data
    attempts.clear()
    assert repo.purge_orphan_references() == 0
    assert attempts == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 10 ** 10000],
                         ids=["nan", "positive-inf", "negative-inf", "huge-integer"])
def test_nonfinite_metadata_is_not_persisted_as_invalid_json(value):
    summary = normalize_image_metadata({"scale": value})
    assert summary is None
    assert json.dumps(summary, allow_nan=False) == "null"


def test_zero_false_and_explicit_empty_win_but_absent_fields_fall_back(tmp_path, monkeypatch):
    repo = Repository(tmp_path)
    job = repo.enqueue([{"owner": "alice", "request": {"prompt": "fallback", "negative_prompt": "old",
                          "uc_preset": "old", "seed": 5, "scale": 4}}])[0]
    repo.transition(job, "done", image_metadata={"seed": 0, "scale": 0, "negative": "",
                     "uc_preset": "", "smea": False})
    repo.write_image(job["id"], picture())
    before = repo.job(job["id"])
    monkeypatch.setattr(repo, "image_path", Mock(side_effect=AssertionError("图库不能回读原图")))
    item = repo.gallery()["items"][0]
    assert item["seed"] == 0 and item["scale"] == 0
    assert item["negative_prompt"] == "" and item["uc_preset"] == ""
    assert item["prompt"] == "fallback"
    assert repo.job(job["id"])["image_metadata"]["smea"] is False
    assert item["negative_source"] == "image"
    assert repo.job(job["id"]) == before


def test_full_known_prompt_is_searchable_but_only_display_is_capped(tmp_path):
    repo = Repository(tmp_path)
    long = "x" * 4100 + " late-needle"
    job = repo.enqueue([{"owner": "alice", "request": {"prompt": "fallback"}}])[0]
    repo.transition(job, "done", image_metadata={"prompt": long})
    repo.write_image(job["id"], picture())
    assert normalize_image_metadata({"prompt": long})["prompt"] == long
    page = repo.gallery(query="late-needle")
    assert page["total"] == 1
    assert page["items"][0]["prompt"] == long[:4000]
    assert repo.gallery_items(query="late-needle")[0]["prompt"] == long[:4000]
    assert repo.job(job["id"])["image_metadata"]["prompt"] == long


def test_old_metadata_marker_does_not_trigger_file_read_or_rewrite(tmp_path):
    repo = Repository(tmp_path)
    long = "x" * 4100 + " legacy-needle"
    job = repo.enqueue([{"owner": "alice", "request": {"prompt": "fallback"}}])[0]
    repo.transition(job, "done", image_metadata={"prompt": long[:4000], "negative_prompt": "old"},
                    image_metadata_checked=2)
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", json.dumps({"prompt": long, "uc": ""}))
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), (10, 20, 30)).save(buffer, "PNG", pnginfo=info)
    data = buffer.getvalue()
    path = repo.write_image(job["id"], data)
    before = repo.job(job["id"])
    with patch.object(Path, "read_bytes", side_effect=AssertionError("旧marker不能触发原图回读")) as reader:
        for _ in range(2):
            assert repo.gallery(query="legacy-needle")["total"] == 0
        item = repo.gallery()["items"][0]
        assert item["prompt"] == long[:4000]
        assert item["negative_prompt"] == "old"
    reader.assert_not_called()
    assert repo.job(job["id"]) == before
    assert repo.job(job["id"])["image_metadata_checked"] == 2
    assert path.read_bytes() == data


def test_hot_task_queries_are_sql_bounded_owner_safe_and_keep_sort(tmp_path, monkeypatch):
    repo = Repository(tmp_path)
    active = next(iter(ACTIVE))
    jobs = repo.enqueue([{"owner": owner, "batch": batch, "request": {"prompt": "x"}}
                         for owner, batch in [("alice", "one"), ("alice", "two"), ("bob", "one")]])
    for index, job in enumerate(jobs):
        repo.transition(job, active if index != 1 else "done", created=index + 1)
    expected = repo.jobs()
    monkeypatch.setattr(repo, "jobs", Mock(side_effect=AssertionError("不应热读全部历史")))
    assert repo.job(jobs[0]["id"], "alice")["id"] == jobs[0]["id"]
    assert repo.job(jobs[0]["id"], "bob") is None
    assert repo.active_jobs() == [expected[0], expected[2]]
    assert repo.active_jobs("alice") == [expected[2]]
    assert repo.jobs_by_batch("one") == [expected[0], expected[2]]
    assert repo.jobs_by_batch("one", "alice") == [expected[2]]
    assert repo.recent_jobs(limit=1) == [expected[0]]
    assert repo.recent_jobs("alice", limit=1) == [expected[1]]
    for invalid in (True, -1, 1001, "1"):
        with pytest.raises(ValueError):
            repo.recent_jobs(limit=invalid)


def test_imported_suffix_names_reserve_120_codepoints(tmp_path):
    repo = Repository(tmp_path)
    name = "树" * 120
    repo.append_entries({"presets": [asdict(Preset("one", name, "nai4")),
                                     asdict(Preset("two", name, "nai4"))], "fragments": []})
    names = [item["name"] for item in repo.document()["presets"]]
    assert len(set(names)) == 2
    assert all(len(value) <= 120 for value in names)
    assert any(value.endswith(" (2)") for value in names)


def test_legacy_injected_store_and_images_are_refused_before_write(tmp_path):
    repo, store, _ = components(tmp_path)
    calls = []

    class LegacyStore:
        def save_asset(self, asset, *, expected_revision):
            calls.append("save")
            return store.save_asset(asset, expected_revision=expected_revision)

    class LegacyImages:
        def reference(self, owner, data):
            calls.append("write")
            return repo.reference(owner, data)

    service = AssetService(LegacyStore(), LegacyImages(), validate_image=verify_image,
                           image_dimensions=image_size)
    with pytest.raises(TypeError):
        service.save_image(caller(), picture(), "legacy")
    assert calls == []
    assert store.list_assets(caller().owner) == []
    assert list((repo.root / "references").iterdir()) == []


@pytest.mark.parametrize("error", [TypeError, OSError])
def test_image_callback_failure_is_not_retried_or_compensated_by_unlink(tmp_path, monkeypatch, error):
    repo, store, service = components(tmp_path)
    calls = []
    original = repo.reference

    def fail_after_write(owner, data, *, transaction=None):
        assert transaction is not None and transaction.in_transaction
        calls.append(original(owner, data, transaction=transaction))
        raise error("写后失败")

    monkeypatch.setattr(repo, "reference", fail_after_write)
    with pytest.raises(error, match="写后失败"):
        service.save_image(caller(), picture(), "failed")
    assert len(calls) == 1
    assert store.list_assets(caller().owner) == []
    assert repo.reference_path(calls[0]).read_bytes() == picture()


def test_in_use_replacement_is_rejected_before_file_callback(tmp_path, monkeypatch):
    repo, store, service = components(tmp_path)
    first = service.save_image(caller(), picture(), "used")
    store.replace_links(first.owner, "recipe", "plan", (first.id,))
    write = Mock(wraps=repo.reference)
    monkeypatch.setattr(repo, "reference", write)
    with pytest.raises(ValueError, match="仍被"):
        service.save_image(caller(), picture(color=(60, 70, 80)), "used", identity=first.id,
                           expected_revision=first.revision)
    write.assert_not_called()
    assert service.read_image(caller(), first.id)[1] == picture()


def test_generation_schema_backfills_current_revision_and_rolls_back_failed_creation(tmp_path):
    repo, _, service = components(tmp_path)
    store = RecipeRepository(repo.connect)
    recipes = RecipeService(store, service, identity_factory=lambda: "plan")
    first = recipes.save(caller(), "same", ImageRequest("nai4c", "tree"))
    current = store.save_recipe(first, expected_revision=first.revision)
    # 合成旧库只有现行记录，初始化必须回填其当前版本。
    with repo.connect() as db:
        db.execute("DELETE FROM recipe_generations")
    restarted = RecipeRepository(repo.connect)
    with pytest.raises(ValueError, match="同名"):
        restarted.save_recipe(replace(current, id="failed"), expected_revision=0)
    with repo.connect() as db:
        assert db.execute("SELECT last_revision FROM recipe_generations WHERE owner=? AND id=?",
                          (first.owner, first.id)).fetchone() == (2,)
        assert db.execute("SELECT 1 FROM recipe_generations WHERE id='failed'").fetchone() is None
    restarted.delete_recipe(first.owner, first.id, expected_revision=2)
    assert restarted.save_recipe(replace(current, name="new"), expected_revision=0).revision == 3


def test_new_thumbnail_is_live_in_preview_gc_and_orphans_use_spy_only(tmp_path, monkeypatch):
    repo = Repository(tmp_path)
    job = repo.enqueue([{"owner": "alice", "request": {"prompt": "x"}}])[0]
    thumbnail = repo.image_thumbnail_path(job["id"])
    orphan = repo.image_thumbnail_path("orphan")
    repo.write(thumbnail, thumbnail_bytes(picture()))
    repo.write(orphan, thumbnail_bytes(picture()))
    original_unlink = Path.unlink
    attempts = []

    def unlink(path, *args, **kwargs):
        if path in (thumbnail, orphan):
            attempts.append(path)
            return None
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert repo.purge_orphan_previews() == 1
    assert attempts == [orphan]
    assert thumbnail.is_file() and orphan.is_file()


def test_full_negative_text_is_queryable_after_display_limit(tmp_path):
    repo = Repository(tmp_path)
    long = "n" * 4100 + " negative-needle"
    job = repo.enqueue([{"owner": "alice", "request": {"prompt": "fallback"}}])[0]
    repo.transition(job, "done", image_metadata={"negative": long})
    repo.write_image(job["id"], picture())
    page = repo.gallery(query="negative-needle")
    assert page["total"] == 1
    assert page["items"][0]["negative_prompt"] == long[:4000]
    assert repo.gallery_items(query="negative-needle")[0]["negative_prompt"] == long[:4000]
    assert repo.job(job["id"])["image_metadata"]["negative_prompt"] == long
