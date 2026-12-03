"""图库备份只用合成原图，检查整库归属、原字节与非执行历史恢复。"""

import io
import json
import time
import unittest
import zipfile
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.asset_service import AssetService
from kira_plugin_nai_studio.core.backup_format import DOCUMENT_NAME, BackupLimits, decode_backup
from kira_plugin_nai_studio.core.backup_repository import BackupRepository
from kira_plugin_nai_studio.core.backup_service import BackupService
from kira_plugin_nai_studio.core.client import image_size, verify_image
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.tests import test_studio as fixtures
from PIL import Image

ADMIN = CallerIdentity("webchat", "admin", "webchat:dm:admin")
ALICE = CallerIdentity("qq", "alice", "qq:gm:room")
BOB = CallerIdentity("qq", "bob", "qq:gm:room")


def image_bytes(color="red", format="PNG"):
    output = io.BytesIO()
    Image.new("RGB", (5, 7), color).save(output, format=format)
    return output.getvalue()


def system(path, actor=ADMIN, *, limits=BackupLimits()):
    repo = Repository(path)
    store = BackupRepository(repo.connect, limits=limits)
    service = BackupService(
        store,
        repo,
        validate_image=verify_image,
        image_dimensions=image_size,
        limits=limits,
        gallery=repo,
        gallery_actor=lambda: actor,
    )
    return repo, service


def add_picture(repo, owner, *, color="red", format="PNG", model="nai-diffusion-4-5-full"):
    data = image_bytes(color, format)
    request = {
        "model": model,
        "prompt": "a small cat | a girl",
        "negative_prompt": "blurry",
        "width": 5,
        "height": 7,
        "steps": 23,
        "scale": 4.5,
        "seed": 97,
        "sampler": "k_euler_ancestral",
        "noise_schedule": "karras",
        "quality": "none",
    }
    job = repo.add_finished(
        {
            "owner": owner,
            "request": request,
            "seed": 97,
            "favorite": True,
            "batch": "saved-batch",
            "generated": True,
            "provider": "synthetic",
            "image_metadata": {"model": model, "prompt": "picture prompt", "source": "nai"},
            "private_runtime_marker": "never-in-gallery-index",
            "sid": "private-chat-address",
            "target": {"internal_id": "private-delivery-target"},
        }
    )
    repo.write_image(job["id"], data)
    return job, data


def manifest(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return json.loads(archive.read(DOCUMENT_NAME)), {
            name: archive.read(name) for name in archive.namelist()
        }


def changed_archive(data, change, *, extra=None):
    document, entries = manifest(data)
    change(document)
    entries[DOCUMENT_NAME] = json.dumps(document, ensure_ascii=False).encode()
    if extra:
        entries.update(extra)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return output.getvalue()


def user_rows(repo):
    with repo.connect() as db:
        return {
            table: db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
            for table in ("tasks", "image_assets", "creation_recipes")
        }


def test_whole_gallery_preserves_owners_original_bytes_and_full_index(tmp_path):
    source, service = system(tmp_path / "source")
    originals = [
        add_picture(source, ALICE.owner),
        add_picture(source, BOB.owner, color="blue", format="JPEG"),
        add_picture(source, ALICE.owner, color="green", format="WEBP", model="nai-diffusion-3"),
    ]
    before = user_rows(source)
    data = service.export(ADMIN, sections="gallery")
    assert service.export(ADMIN, sections="gallery") == data
    document, entries = manifest(data)
    assert document["version"] == 2
    assert set(document["sections"]) == {"gallery"}
    records = document["sections"]["gallery"]
    assert {item["owner"] for item in records} == {ALICE.owner, BOB.owner}
    text = json.dumps(document)
    assert "never-in-gallery-index" not in text
    assert "private-chat-address" not in text
    assert "private-delivery-target" not in text
    decoded = decode_backup(ADMIN.owner, data)
    assert len(decoded.gallery) == 3
    target, restoring = system(tmp_path / "target")
    outcome = restoring.import_archive(ADMIN, data).record()
    assert outcome["gallery"] == 3
    assert len(outcome["gallery_ids"]) == 3
    for original, raw in originals:
        new_id = outcome["gallery_ids"][original["id"]]
        stored = target.job(new_id)
        assert stored["owner"] == original["owner"]
        assert stored["request"] == original["request"]
        assert stored["image_metadata"] == original["image_metadata"]
        assert stored["created"] == original["created"]
        assert stored["favorite"] is True
        assert stored["batch"] == original["batch"]
        assert stored["state"] == "done"
        assert stored["gallery_restore"] is True
        assert target.image_path(new_id).read_bytes() == raw
    assert target.active_jobs() == []
    assert target.recent_jobs(ALICE.owner, limit=1) == []
    assert target.gallery(query="picture prompt")["total"] == 3
    assert target.gallery()["total"] == 3
    assert user_rows(source) == before
    assert len([name for name in entries if name.startswith("images/")]) == 3


def test_restored_gallery_survives_automatic_age_and_capacity_cleanup(tmp_path):
    source, exporting = system(tmp_path / "source")
    target, restoring = system(tmp_path / "target")
    now = time.time()

    def picture_at(repo, owner, created, color):
        job, raw = add_picture(repo, owner, color=color)
        repo.favorite_gallery_image(job["id"], False)
        with repo.connect() as db:
            db.execute(
                "UPDATE tasks SET created=?, data=json_set(data,'$.created',?) WHERE id=?",
                (created, created, job["id"]),
            )
        return job["id"], raw

    old, _ = picture_at(target, ALICE.owner, now - 10 * 86400, "red")
    current, current_bytes = picture_at(target, ALICE.owner, now - 1, "blue")
    restored = [
        picture_at(source, BOB.owner, now - 30 * 86400, "green"),
        picture_at(source, BOB.owner, now, "yellow"),
    ]
    mapping = restoring.import_archive(ADMIN, exporting.export(ADMIN, sections="gallery"))
    ids = mapping.record()["gallery_ids"]
    assert target.enforce_image_limit(max_images=1, retention_days=7) == 1
    assert target.job(old) is None
    assert target.image_path(current).read_bytes() == current_bytes
    for original, raw in restored:
        saved = target.job(ids[original])
        assert saved["owner"] == BOB.owner and saved["favorite"] is False
        assert target.image_path(saved["id"]).read_bytes() == raw


def test_existing_gallery_collision_never_overwrites_row_or_file(tmp_path):
    repo, service = system(tmp_path)
    first, raw = add_picture(repo, ALICE.owner)
    path = repo.image_path(first["id"])
    timestamp = path.stat().st_mtime_ns
    old = repo.job(first["id"])
    data = service.export(ADMIN, sections="gallery")
    result = service.import_archive(ADMIN, data).record()
    imported = result["gallery_ids"][first["id"]]
    assert imported != first["id"]
    assert repo.job(first["id"]) == old
    assert path.read_bytes() == raw and path.stat().st_mtime_ns == timestamp
    assert repo.image_path(imported).read_bytes() == raw
    assert repo.job(imported)["owner"] == ALICE.owner


def test_gallery_and_assets_share_declared_image_blobs(tmp_path):
    repo, service = system(tmp_path)
    _, raw = add_picture(repo, ALICE.owner)
    assets = AssetRepository(repo.connect)
    pictures = AssetService(assets, repo, validate_image=verify_image, image_dimensions=image_size)
    pictures.save_image(ADMIN, raw, "same-picture")
    data = service.export(ADMIN, sections="assets,gallery")
    document, entries = manifest(data)
    assert set(document["sections"]) == {"assets", "gallery"}
    assert len([name for name in entries if name.startswith("images/")]) == 1
    assert len(decode_backup(ADMIN.owner, data).gallery) == 1


def test_gallery_bad_records_are_rejected_before_any_import(tmp_path):
    source, service = system(tmp_path / "source")
    add_picture(source, ALICE.owner)
    data = service.export(ADMIN, sections="gallery")
    target, restore = system(tmp_path / "target")
    add_picture(target, BOB.owner, color="blue")
    before = user_rows(target)
    bad_fields = [
        ("owner", ""),
        ("created", True),
        ("favorite", 1),
        ("byte_size", 1),
        ("width", 6),
        ("image_digest", "0" * 64),
        ("blob", "../outside.png"),
        ("id", "../outside"),
        ("request", {"api_key": "not-a-real-key"}),
    ]
    for field, value in bad_fields:
        bad = changed_archive(
            data, lambda doc: doc["sections"]["gallery"][0].__setitem__(field, value)
        )
        with pytest.raises(ValueError):
            restore.import_archive(ADMIN, bad)
        assert user_rows(target) == before
    duplicate = changed_archive(
        data, lambda doc: doc["sections"]["gallery"].append(dict(doc["sections"]["gallery"][0]))
    )
    with pytest.raises(ValueError):
        restore.import_archive(ADMIN, duplicate)
    undeclared = changed_archive(
        data, lambda _: None, extra={"images/" + "a" * 64 + ".bin": b"undeclared"}
    )
    with pytest.raises(ValueError):
        restore.import_archive(ADMIN, undeclared)
    assert user_rows(target) == before


def test_gallery_import_requires_admin_port_before_other_segments_write(tmp_path):
    source, service = system(tmp_path / "source")
    _, raw = add_picture(source, ALICE.owner)
    pictures = AssetService(
        AssetRepository(source.connect),
        source,
        validate_image=verify_image,
        image_dimensions=image_size,
    )
    pictures.save_image(ADMIN, raw, "paint")
    data = service.export(ADMIN, sections="assets,gallery")
    target = Repository(tmp_path / "target")
    plain = BackupService(
        BackupRepository(target.connect),
        target,
        validate_image=verify_image,
        image_dimensions=image_size,
    )
    before = user_rows(target)
    with pytest.raises(ValueError, match="图库"):
        plain.import_archive(ADMIN, data)
    assert user_rows(target) == before
    service.gallery_actor = lambda: BOB
    with patch.object(
        source, "gallery_snapshot", Mock(side_effect=AssertionError("must not read"))
    ):
        with pytest.raises(ValueError, match="图库"):
            service.export(ADMIN, sections="gallery")


def test_gallery_write_failure_rolls_back_assets_and_visible_history(tmp_path):
    source, service = system(tmp_path / "source")
    _, raw = add_picture(source, ALICE.owner)
    pictures = AssetService(
        AssetRepository(source.connect),
        source,
        validate_image=verify_image,
        image_dimensions=image_size,
    )
    pictures.save_image(ADMIN, raw, "paint")
    data = service.export(ADMIN, sections="assets,gallery")
    target, restore = system(tmp_path / "target")
    before = user_rows(target)
    with patch.object(target, "write_gallery_original", side_effect=OSError("synthetic disk full")):
        with pytest.raises(ValueError):
            restore.import_archive(ADMIN, data)
    assert user_rows(target) == before
    assert target.gallery()["total"] == 0


def test_gallery_limits_and_default_sections_stay_unchanged(tmp_path):
    repo, service = system(tmp_path)
    add_picture(repo, ALICE.owner)
    add_picture(repo, BOB.owner, color="blue")
    normal = service.export(ADMIN)
    assert manifest(normal)[0]["version"] == 2
    assert decode_backup(ADMIN.owner, normal).gallery == ()
    service.limits = replace(service.limits, entries=2)
    with pytest.raises(ValueError, match="数量|条目"):
        service.export(ADMIN, sections="gallery")


class GalleryBackupAPITests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.ApiTests.asyncSetUp
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    async def test_admin_whole_gallery_export_import_never_generates_or_sends(self):
        repo = self.plugin.repo
        originals = [add_picture(repo, ALICE.owner), add_picture(repo, BOB.owner, color="blue")]
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("unexpected generation"))
        send = AsyncMock(side_effect=AssertionError("unexpected delivery"))
        with patch.object(type(self.plugin.ctx), "send_message_chain", send):
            self.http.cookies.set("kira_token", self.token)
            prefix = "/api/plugin/kira_plugin_nai_studio/creation-backup/"
            info = (await self.http.get(prefix + "info")).json()
            assert "gallery" in info["sections"]
            response = await self.http.get(prefix + "export", params={"sections": "gallery"})
            assert response.status_code == 200, response.text
            result = await self.http.post(
                prefix + "import",
                content=response.content,
                headers={"Content-Type": "application/zip"},
            )
            assert result.status_code == 200, result.text
            result = result.json()
            assert result["gallery"] == 2
            for old, raw in originals:
                new_id = result["gallery_ids"][old["id"]]
                assert new_id != old["id"]
                assert repo.job(new_id)["owner"] == old["owner"]
                assert repo.image_path(new_id).read_bytes() == raw
            assert repo.active_jobs() == []
        self.plugin.client.generate.assert_not_awaited()
        send.assert_not_awaited()
