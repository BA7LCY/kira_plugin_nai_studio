"""备份补强只用独占目录、合成调用者、原图和真实事务。"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from fastapi import FastAPI, HTTPException, Request
from kira_plugin_nai_studio.core.assets import CreationConflict, ImageAsset, asset_record
from kira_plugin_nai_studio.core.backup_api import BackupAPI, BackupDownload
from kira_plugin_nai_studio.core.backup_blobs import BLOCK_SIZE
from kira_plugin_nai_studio.core.backup_format import (
    DOCUMENT_NAME,
    BackupContents,
    decode_backup,
    encode_backup_v2,
)
from kira_plugin_nai_studio.core.backup_repository import BackupRepository, ImportOutcome
from kira_plugin_nai_studio.core.backup_service import BackupService
from kira_plugin_nai_studio.core.client import image_size, verify_image
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.recipe_repository import RecipeRepository
from kira_plugin_nai_studio.core.recipes import CreationRecipe, RecipeInputs, recipe_record
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.main import NaiStudio
from PIL import Image


def picture(format="PNG"):
    output = io.BytesIO()
    Image.new("RGB", (3, 4), (24, 56, 78)).save(output, format=format)
    return output.getvalue()


def image_archive(data, owner, *, identity="picture"):
    digest = hashlib.sha256(data).hexdigest()
    asset = ImageAsset(identity, owner, "合成图片", hashlib.sha256(owner.encode() + data).hexdigest(),
                       digest, len(data), 3, 4)
    return encode_backup_v2(owner, BackupContents(((asset, data),), ()))


class SyntheticImages:
    """只创建新图片；写入过程可在同一事务中设置可控屏障。"""

    def __init__(self, root):
        self.root = root
        self.root.mkdir()
        self.before_write = None
        self.transactions = []
        self.transaction_active = []

    def reference_path(self, identity):
        return self.root / (identity + ".bin")

    def reference(self, owner, data, *, transaction=None):
        self.transactions.append(transaction)
        self.transaction_active.append(transaction is not None and transaction.in_transaction)
        if self.before_write is not None:
            self.before_write()
        identity = hashlib.sha256(owner.encode() + data).hexdigest()
        path = self.reference_path(identity)
        with path.open("xb") as target:
            target.write(data)
        return identity


class BackupHardeningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="backup-hardening-"))
        self.database = self.root / "synthetic.sqlite3"
        self.images = SyntheticImages(self.root / "images")
        self.caller = CallerIdentity("synthetic", "alice", "synthetic:room")
        self.other = CallerIdentity("synthetic", "bob", "synthetic:room")
        self.current = self.caller
        self.store = BackupRepository(self.connect, clock=lambda: 300.0)
        self.service = BackupService(self.store, self.images, validate_image=verify_image,
                                     image_dimensions=image_size)
        self.api = BackupAPI(self.service, self.actor)
        self.archive = image_archive(picture(), self.caller.owner)
        self.app = FastAPI()
        # 经过实际入口：导入要读取配置版本，并与预设写入共用锁。
        self.boundary = SimpleNamespace(backup_api=self.api, plugin_cfg={}, presets_lock=asyncio.Lock())
        self.app.post("/import")(self.import_route)
        self.app.get("/export")(self.export_route)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://synthetic")

    async def asyncTearDown(self):
        await self.client.aclose()

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.database, timeout=5)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def actor(self):
        if isinstance(self.current, Exception):
            raise self.current
        return self.current

    async def import_route(self, request: Request):
        return await NaiStudio.api_backup_import(self.boundary, request)

    async def export_route(self):
        return await NaiStudio.api_backup_export(self.boundary)

    def count(self, owner=None):
        with self.connect() as database:
            return database.execute("SELECT count(*) FROM image_assets WHERE owner=?",
                                    (owner or self.caller.owner,)).fetchone()[0]

    async def wait_entered(self, event):
        self.assertTrue(await asyncio.to_thread(event.wait, 5), "合成线程没有进入屏障")

    async def test_cancelled_import_joins_commit_and_keeps_transfer_exclusive(self):
        entered, release, second_entered = Event(), Event(), Event()
        writes = []

        def gate():
            writes.append(1)
            if len(writes) == 1:
                entered.set()
                if not release.wait(5):
                    raise AssertionError("合成写入屏障没有释放")
            else:
                second_entered.set()

        self.images.before_write = gate
        pending = asyncio.create_task(self.client.post("/import", content=self.archive))
        second = None
        try:
            await self.wait_entered(entered)
            self.assertEqual(self.count(), 0)
            pending.cancel()
            await asyncio.sleep(0)
            pending.cancel()
            await asyncio.sleep(0)
            self.assertFalse(pending.done(), "取消不能先退出仍在提交的线程")
            self.assertTrue(self.api.transfer.locked())
            second = asyncio.create_task(self.client.post("/import", content=self.archive))
            await asyncio.sleep(0)
            self.assertFalse(second.done())
            self.assertFalse(second_entered.is_set())
            release.set()
            result = await asyncio.wait_for(pending, 5)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()["assets"], 1)
            result2 = await asyncio.wait_for(second, 5)
            self.assertEqual(result2.status_code, 200, result2.text)
            self.assertEqual(self.count(), 2)
            self.assertFalse(self.api.transfer.locked())
        finally:
            release.set()
            await asyncio.gather(*(item for item in (pending, second) if item is not None), return_exceptions=True)

    async def test_cancelled_waiter_never_starts_an_import(self):
        async with self.api.transfer:
            pending = asyncio.create_task(self.client.post("/import", content=self.archive))
            await asyncio.sleep(0)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            self.assertTrue(self.api.transfer.locked())
            self.assertEqual(self.count(), 0)
            self.assertEqual(list(self.images.root.iterdir()), [])
        self.assertFalse(self.api.transfer.locked())

    async def test_cancelled_upload_never_starts_a_transaction(self):
        entered, release = asyncio.Event(), asyncio.Event()

        class Stream:
            async def stream(inner):
                yield self.archive[:8]
                entered.set()
                await release.wait()
                yield self.archive[8:]

        pending = asyncio.create_task(self.api.import_archive(Stream()))
        await asyncio.wait_for(entered.wait(), 5)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertFalse(self.api.transfer.locked())
        self.assertEqual(self.count(), 0)
        self.assertEqual(list(self.images.root.iterdir()), [])

    async def test_cancelled_import_reports_real_rollback_and_does_not_retry(self):
        entered, release = Event(), Event()
        calls = []

        def fail():
            calls.append(1)
            entered.set()
            if not release.wait(5):
                raise AssertionError("合成失败屏障没有释放")
            raise ValueError("合成事务写入失败")

        self.images.before_write = fail
        pending = asyncio.create_task(self.client.post("/import", content=self.archive))
        try:
            await self.wait_entered(entered)
            pending.cancel()
            await asyncio.sleep(0)
            self.assertTrue(self.api.transfer.locked())
            release.set()
            result = await asyncio.wait_for(pending, 5)
            self.assertEqual(result.status_code, 422, result.text)
            self.assertIn("合成事务写入失败", result.text)
            self.assertEqual(self.count(), 0)
            self.assertEqual(calls, [1])
            self.assertEqual(list(self.images.root.iterdir()), [])
        finally:
            release.set()
            await asyncio.gather(pending, return_exceptions=True)

    async def test_cancelled_export_joins_before_unlock_and_remains_cancelled(self):
        entered, release = Event(), Event()

        def export(_caller, output, **options):
            entered.set()
            if not release.wait(5):
                raise AssertionError("合成导出屏障没有释放")
            output.write(b"synthetic export")

        self.service.export_to = export
        pending = asyncio.create_task(self.api.export())
        try:
            await self.wait_entered(entered)
            pending.cancel()
            await asyncio.sleep(0)
            self.assertFalse(pending.done())
            self.assertTrue(self.api.transfer.locked())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(pending, 5)
            self.assertFalse(self.api.transfer.locked())
        finally:
            release.set()
            await asyncio.gather(pending, return_exceptions=True)

    async def test_backup_download_chunks_and_closes_after_disconnect(self):
        size = BLOCK_SIZE * 2 + 3
        source = io.BytesIO(b"x" * size)
        response = BackupDownload(source, size, {})
        bodies = []

        async def send(message):
            if message["type"] == "http.response.body":
                self.assertFalse(source.closed)
                bodies.append(len(message["body"]))
                if len(bodies) == 2:
                    raise RuntimeError("合成下载断开")

        with self.assertRaisesRegex(RuntimeError, "合成下载断开"):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send)
        self.assertEqual(bodies, [BLOCK_SIZE, BLOCK_SIZE])
        self.assertTrue(source.closed)

    async def test_committed_identity_change_is_explicit_without_original_result(self):
        original = self.service.import_file

        def change_after_commit(caller, data):
            outcome = original(caller, data)
            self.current = self.other
            return outcome

        self.service.import_file = change_after_commit
        result = await self.client.post("/import", content=self.archive)
        self.assertEqual(result.status_code, 409, result.text)
        detail = result.json()["detail"]
        self.assertTrue(detail["accepted"])
        self.assertEqual(detail["status"], "committed")
        self.assertIn("请勿重复导入", detail["message"])
        for private in ("asset_ids", "recipe_ids", "picture", self.caller.owner, self.other.owner):
            self.assertNotIn(private, result.text)
        self.assertEqual(self.count(), 1)
        self.assertEqual(self.count(self.other.owner), 0)

    async def test_committed_identity_source_failure_keeps_accepted_feedback(self):
        original = self.service.import_file

        def close_after_commit(caller, data):
            outcome = original(caller, data)
            self.current = ValueError("合成身份来源已关闭")
            return outcome

        self.service.import_file = close_after_commit
        result = await self.client.post("/import", content=self.archive)
        self.assertEqual(result.status_code, 409, result.text)
        self.assertEqual(result.json()["detail"]["status"], "committed")
        self.assertTrue(result.json()["detail"]["accepted"])
        self.assertNotIn("合成身份来源已关闭", result.text)
        self.assertEqual(self.count(), 1)

    async def test_identity_changes_during_upload_before_commit_write_nothing(self):
        class Stream:
            async def stream(inner):
                yield self.archive
                self.current = self.other

        with self.assertRaises(HTTPException) as caught:
            await self.api.import_archive(Stream())
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(self.count(), 0)
        self.assertEqual(self.count(self.other.owner), 0)
        self.assertEqual(list(self.images.root.iterdir()), [])

    async def test_new_explicit_identical_import_is_still_an_append(self):
        first = await self.client.post("/import", content=self.archive)
        second = await self.client.post("/import", content=self.archive)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertNotEqual(first.json()["asset_ids"], second.json()["asset_ids"])
        self.assertEqual(self.count(), 2)
        self.assertEqual(len(self.images.transactions), 1)
        self.assertEqual(len(list(self.images.root.iterdir())), 1)

    async def test_original_formats_preserve_all_bytes_digest_and_dimensions(self):
        for format in ("PNG", "JPEG", "WEBP"):
            with self.subTest(format=format):
                data = picture(format)
                result = await self.client.post("/import", content=image_archive(data, self.caller.owner,
                                                                                identity=format.lower()))
                self.assertEqual(result.status_code, 200, result.text)
                asset = next(item for item in self.store.snapshot(self.caller.owner).assets if item.id == format.lower())
                self.assertEqual(asset.image_digest, hashlib.sha256(data).hexdigest())
                self.assertEqual((asset.width, asset.height, asset.byte_size), (3, 4, len(data)))
                self.assertEqual(self.images.reference_path(asset.image_reference).read_bytes(), data)
        exported = await self.client.get("/export")
        self.assertEqual(exported.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
            for format in ("PNG", "JPEG", "WEBP"):
                data = picture(format)
                self.assertEqual(archive.read("images/" + hashlib.sha256(data).hexdigest() + ".bin"), data)

    async def test_nested_zip_is_rejected_before_image_write_even_with_unchanged_validator_result(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("picture.png", picture())
        self.service.validate_image = lambda data: data
        result = await self.client.post("/import", content=image_archive(output.getvalue(), self.caller.owner))
        self.assertEqual(result.status_code, 422, result.text)
        self.assertEqual(self.count(), 0)
        self.assertEqual(self.images.transactions, [])
        self.assertEqual(list(self.images.root.iterdir()), [])

    async def test_export_rejects_old_container_records_without_changing_stored_bytes(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("picture.png", picture())
        data = output.getvalue()
        asset = ImageAsset("old-container", self.caller.owner, "合成旧记录",
                           hashlib.sha256(self.caller.owner.encode() + data).hexdigest(),
                           hashlib.sha256(data).hexdigest(), len(data), 3, 4)
        self.store.import_contents(self.caller.owner, BackupContents(((asset, data),), ()),
                                   write_image=self.images.reference)
        path = self.images.reference_path(asset.image_reference)
        before = path.stat().st_mtime_ns
        response = await self.client.get("/export")
        self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(path.stat().st_mtime_ns, before)
        self.assertEqual(self.count(), 1)

    async def test_validator_cannot_rewrite_original_bytes_or_return_nonbytes(self):
        for returned in (picture("JPEG"), None, True, bytearray(picture())):
            with self.subTest(returned_type=type(returned).__name__):
                self.service.validate_image = lambda _data, value=returned: value
                result = await self.client.post("/import", content=self.archive)
                self.assertEqual(result.status_code, 422, result.text)
                self.assertEqual(self.count(), 0)
                self.assertEqual(list(self.images.root.iterdir()), [])

    async def test_corrupt_crc_digest_and_size_limit_are_rejected_without_write(self):
        damaged = bytearray(self.archive)
        damaged[damaged.index(picture())] ^= 1
        bad_digest = hashlib.sha256(b"bad").hexdigest()
        asset = ImageAsset("picture", self.caller.owner, "合成图片", "a" * 64, bad_digest, len(picture()), 3, 4)
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr(DOCUMENT_NAME, json.dumps({"kind": "nai-studio-creation-backup", "version": 2,
                "sections": {"assets": [{**asset_record(asset), "image_digest": bad_digest,
                                          "blob": f"images/{bad_digest}.bin"}]}}))
            archive.writestr(f"images/{bad_digest}.bin", picture())
        damaged_cases = (
            (bytes(damaged), "备份压缩包或文档已损坏"),
            (output.getvalue(), "备份原图大小或摘要不一致"),
            (b"PK\x03\x04broken", "备份压缩包或文档已损坏"),
        )
        for bad, reason in damaged_cases:
            with self.subTest(size=len(bad)):
                with self.assertRaisesRegex(ValueError, reason):
                    decode_backup(self.caller.owner, bad)
                result = await self.client.post("/import", content=bad)
                self.assertEqual(result.status_code, 422, result.text)
                self.assertIn(reason, result.json()["detail"])
                self.assertEqual(self.count(), 0)
        self.service.limits = replace(self.service.limits, archive_bytes=len(self.archive) - 1)
        result = await self.client.post("/import", content=self.archive)
        self.assertEqual(result.status_code, 413, result.text)
        self.assertEqual(self.count(), 0)
        self.assertEqual(list(self.images.root.iterdir()), [])
        self.service.limits = replace(self.service.limits, archive_bytes=len(self.archive))
        self.assertEqual((await self.client.post("/import", content=self.archive)).status_code, 200)
        self.assertEqual(self.count(), 1)

    async def test_image_write_receives_the_same_open_database_transaction(self):
        result = await self.client.post("/import", content=self.archive)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(len(self.images.transactions), 1)
        self.assertIsInstance(self.images.transactions[0], sqlite3.Connection)
        self.assertEqual(self.images.transaction_active, [True])

    async def test_legacy_writer_signature_is_refused_without_retry(self):
        data = picture()
        contents = BackupContents(((ImageAsset("legacy", self.caller.owner, "合成图片",
            hashlib.sha256(self.caller.owner.encode() + data).hexdigest(), hashlib.sha256(data).hexdigest(),
            len(data), 3, 4), data),), ())
        write = Mock(side_effect=lambda owner, image: hashlib.sha256(owner.encode() + image).hexdigest())
        def legacy(owner, image):
            return write(owner, image)
        with self.assertRaises(TypeError):
            self.store.import_contents(self.caller.owner, contents, write_image=legacy)
        write.assert_not_called()
        self.assertEqual(self.count(), 0)

    async def test_cancelled_committed_import_with_changed_actor_never_serializes_old_result(self):
        entered, release = Event(), Event()
        original = self.service.import_file

        def change_after_commit(caller, data):
            outcome = original(caller, data)
            entered.set()
            if not release.wait(5):
                raise AssertionError("合成提交屏障没有释放")
            self.current = self.other
            return outcome

        self.service.import_file = change_after_commit
        with patch.object(ImportOutcome, "record", side_effect=AssertionError("旧结果不能序列化")) as record:
            pending = asyncio.create_task(self.client.post("/import", content=self.archive))
            try:
                await self.wait_entered(entered)
                self.assertEqual(self.count(), 1)
                pending.cancel()
                await asyncio.sleep(0)
                self.assertTrue(self.api.transfer.locked())
                self.assertFalse(pending.done())
                release.set()
                result = await asyncio.wait_for(pending, 5)
                self.assertEqual(result.status_code, 409, result.text)
                self.assertTrue(result.json()["detail"]["accepted"])
                record.assert_not_called()
                self.assertEqual(self.count(self.other.owner), 0)
                for private in ("asset_ids", "recipe_ids", self.caller.owner):
                    self.assertNotIn(private, result.text)
            finally:
                release.set()
                await asyncio.gather(pending, return_exceptions=True)

    async def test_cancelled_import_with_untyped_result_is_not_claimed_as_committed(self):
        entered, release = Event(), Event()

        def invalid(_caller, _data):
            entered.set()
            if not release.wait(5):
                raise AssertionError("合成无效结果屏障没有释放")
            return {"accepted": True, "assets": 1}

        self.service.import_file = invalid
        pending = asyncio.create_task(self.client.post("/import", content=self.archive))
        try:
            await self.wait_entered(entered)
            pending.cancel()
            await asyncio.sleep(0)
            self.assertTrue(self.api.transfer.locked())
            self.assertFalse(pending.done())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(pending, 5)
            self.assertEqual(self.count(), 0)
            self.assertFalse(self.api.transfer.locked())
        finally:
            release.set()
            await asyncio.gather(pending, return_exceptions=True)

    async def test_worker_own_cancellation_does_not_loop_or_claim_acceptance(self):
        def cancel():
            raise asyncio.CancelledError("合成线程自身取消")

        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(BackupAPI.invoke(cancel, accepted_import=True), 5)

    async def test_legacy_image_reference_signature_is_refused(self):
        original = self.images.reference

        def reference(owner, data):
            return original(owner, data)

        self.images.reference = reference
        with self.assertRaises(TypeError):
            await self.client.post("/import", content=self.archive)
        self.assertEqual(self.images.transactions, [])
        self.assertEqual(self.count(), 0)
        self.assertEqual(list(self.images.root.iterdir()), [])

    async def test_image_reference_internal_typeerror_is_not_retried(self):
        calls = []

        def reference(owner, data, *, transaction=None):
            calls.append(transaction)
            raise TypeError("合成原图存储内部错误")

        self.images.reference = reference
        with self.assertRaisesRegex(TypeError, "合成原图存储内部错误"):
            await self.client.post("/import", content=self.archive)
        self.assertEqual(len(calls), 1)
        self.assertIsInstance(calls[0], sqlite3.Connection)
        self.assertEqual(self.count(), 0)
        self.assertEqual(list(self.images.root.iterdir()), [])

    async def test_real_repository_transaction_bridge_and_main_round_trip(self):
        repo = Repository(self.root / "storage")
        store = BackupRepository(repo.connect, clock=lambda: 300.0)
        self.service = BackupService(store, repo, validate_image=verify_image, image_dimensions=image_size)
        self.api.service = self.service
        original = repo.reference
        transactions = []

        def reference(owner, data, *, transaction=None):
            transactions.append(transaction is not None and transaction.in_transaction)
            return original(owner, data, transaction=transaction)

        repo.reference = reference
        for format in ("PNG", "JPEG", "WEBP"):
            with self.subTest(format=format):
                data = picture(format)
                result = await asyncio.wait_for(self.client.post("/import", content=image_archive(
                    data, self.caller.owner, identity=format.lower())), 5)
                self.assertEqual(result.status_code, 200, result.text)
                asset = next(item for item in store.snapshot(self.caller.owner).assets if item.id == format.lower())
                self.assertEqual(repo.reference_path(asset.image_reference).read_bytes(), data)
                self.assertEqual((asset.image_digest, asset.byte_size), (hashlib.sha256(data).hexdigest(), len(data)))
        self.assertEqual(transactions, [True, True, True])
        response = await self.client.get("/export")
        self.assertEqual(response.status_code, 200, response.text)
        contents = decode_backup(self.caller.owner, response.content)
        self.assertEqual(len(contents.assets), 3)
        self.assertEqual({asset.image_digest: data for asset, data in contents.assets},
                         {hashlib.sha256(picture(format)).hexdigest(): picture(format)
                          for format in ("PNG", "JPEG", "WEBP")})

    async def test_cross_owner_append_only_adds_its_generation_and_preserves_other_tables(self):
        repo = Repository(self.root / "storage")
        store = BackupRepository(repo.connect, clock=lambda: 300.0)
        self.service = BackupService(store, repo, validate_image=verify_image, image_dimensions=image_size)
        self.api.service = self.service
        owner = self.caller.owner
        recipe = CreationRecipe("recipe", owner, "方案", ImageRequest("nai4", "tree"), RecipeInputs(image="picture"))
        contents = BackupContents(decode_backup(owner, self.archive).assets, (recipe,))
        archive = encode_backup_v2(owner, contents)
        self.assertEqual((await self.client.post("/import", content=archive)).status_code, 200)
        other = type(self.caller)("qq", "other", "qq:gm:room")
        self.current = other
        self.assertEqual((await self.client.post("/import", content=archive)).status_code, 200)
        previous = store.snapshot(other.owner)

        def tables_snapshot():
            with repo.connect() as db:
                names = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                return {name: db.execute(f"SELECT * FROM {name}").fetchall() for name in names
                        if name not in {"image_assets", "creation_recipes", "asset_links", "recipe_generations"}}

        before = tables_snapshot()
        with repo.connect() as db:
            generations = db.execute("SELECT owner,id,last_revision FROM recipe_generations ORDER BY owner,id").fetchall()
        result = await self.client.post("/import", content=archive)
        self.assertEqual(result.status_code, 200, result.text)
        mapped_asset = result.json()["asset_ids"]["picture"]
        mapped_recipe = result.json()["recipe_ids"]["recipe"]
        self.assertNotEqual(mapped_asset, "picture")
        self.assertNotEqual(mapped_recipe, "recipe")
        current = store.snapshot(other.owner)
        self.assertEqual(next(asset for asset in current.assets if asset.id == "picture"), previous.assets[0])
        self.assertEqual(next(plan for plan in current.recipes if plan.id == "recipe"), previous.recipes[0])
        imported = next(plan for plan in current.recipes if plan.id == mapped_recipe)
        self.assertEqual((imported.name, imported.revision, imported.inputs.image), ("方案 (2)", 1, mapped_asset))
        self.assertEqual(tables_snapshot(), before)
        with repo.connect() as db:
            self.assertEqual(db.execute("SELECT owner,id,last_revision FROM recipe_generations ORDER BY owner,id").fetchall(),
                             sorted(generations + [(other.owner, mapped_recipe, 1)]))
            self.assertEqual(db.execute("SELECT asset_id FROM asset_links WHERE owner=? AND source_id=?",
                                        (other.owner, mapped_recipe)).fetchall(), [(mapped_asset,)])

    async def test_recipe_first_import_records_generation_without_cross_owner_reservation(self):
        foreign = type(self.caller)("qq", "other", "qq:gm:room")
        with self.connect() as db:
            RecipeRepository._remember_generation(db, foreign.owner, "plan", 7)
        recipe = CreationRecipe("plan", self.caller.owner, "方案", ImageRequest("nai4", "tree"))
        result = await self.client.post("/import", content=encode_backup_v2(
            self.caller.owner, BackupContents((), (recipe,))))
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["recipe_ids"], {"plan": "plan"})
        self.assertEqual(self.store.snapshot(self.caller.owner).recipes[0].revision, 1)
        with self.connect() as db:
            self.assertEqual(db.execute("SELECT last_revision FROM recipe_generations WHERE owner=? AND id=?",
                                        (self.caller.owner, "plan")).fetchone(), (1,))
            self.assertEqual(db.execute("SELECT last_revision FROM recipe_generations WHERE owner=? AND id=?",
                                        (foreign.owner, "plan")).fetchone(), (7,))

    async def test_deleted_recipe_import_reserves_history_and_rejects_stale_revision(self):
        recipes = RecipeRepository(self.connect, clock=lambda: 100.0)
        original = recipes.save_recipe(CreationRecipe("plan", self.caller.owner, "方案", ImageRequest("nai4", "tree")),
                                       expected_revision=0)
        latest = recipes.save_recipe(replace(original, description="更新"), expected_revision=1)
        archive = encode_backup_v2(self.caller.owner, BackupContents((), (original,)))
        self.assertTrue(recipes.delete_recipe(self.caller.owner, "plan", expected_revision=latest.revision))
        result = await self.client.post("/import", content=archive)
        self.assertEqual(result.status_code, 200, result.text)
        imported_id = result.json()["recipe_ids"]["plan"]
        self.assertNotEqual(imported_id, "plan")
        imported = recipes.get_recipe(self.caller.owner, imported_id)
        self.assertEqual((imported.revision, imported.name, imported.request), (1, "方案", original.request))
        self.assertIsNone(recipes.get_recipe(self.caller.owner, "plan"))
        with self.assertRaises(CreationConflict):
            recipes.save_recipe(replace(original, description="过时修改"), expected_revision=1)
        with self.connect() as db:
            self.assertEqual(db.execute("SELECT id,last_revision FROM recipe_generations WHERE owner=? ORDER BY id",
                                        (self.caller.owner,)).fetchall(), sorted([("plan", 2), (imported_id, 1)]))
        recreated = recipes.save_recipe(replace(original, name="重建"), expected_revision=0)
        self.assertEqual(recreated.revision, 3)
        self.assertEqual(recipes.get_recipe(self.caller.owner, imported_id), imported)

    async def test_recipe_generation_inserts_roll_back_with_later_recipe_failure(self):
        recipes = tuple(CreationRecipe(f"plan{index}", self.caller.owner, f"方案{index}", ImageRequest("nai4", "tree"))
                        for index in (1, 2))
        archive = encode_backup_v2(self.caller.owner, BackupContents((), recipes))
        with patch.object(RecipeRepository, "_replace_inputs", side_effect=[None, ValueError("合成方案关联内部错误")]):
            result = await self.client.post("/import", content=archive)
        self.assertEqual(result.status_code, 422, result.text)
        self.assertEqual(result.json()["detail"], "合成方案关联内部错误")
        with self.connect() as db:
            for table in ("creation_recipes", "recipe_generations", "asset_links"):
                self.assertEqual(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)

    async def test_generation_markers_do_not_count_as_current_recipe_capacity(self):
        recipe = CreationRecipe("plan", self.caller.owner, "方案", ImageRequest("nai4", "tree"),
                                revision=1, created_at=200.0, updated_at=200.0)
        self.store.max_document_bytes = len(json.dumps(recipe_record(recipe), ensure_ascii=False).encode("utf-8"))
        with self.connect() as db:
            db.executemany("INSERT INTO recipe_generations(owner,id,last_revision) VALUES(?,?,?)",
                           ((self.caller.owner, f"old{index}", 100) for index in range(100)))
        result = await self.client.post("/import", content=encode_backup_v2(self.caller.owner, BackupContents((), (recipe,))))
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["recipe_ids"], {"plan": "plan"})
        with self.connect() as db:
            self.assertEqual(db.execute("SELECT sum(bytes) FROM creation_recipes WHERE owner=?",
                                        (self.caller.owner,)).fetchone()[0], self.store.max_document_bytes)
            self.assertEqual(db.execute("SELECT count(*) FROM recipe_generations WHERE owner=?",
                                        (self.caller.owner,)).fetchone()[0], 101)

    async def test_transactional_writer_typeerror_is_not_retried_as_legacy(self):
        calls = []

        def write(owner, data, *, transaction=None):
            calls.append(transaction)
            raise TypeError("合成写入内部错误")

        with self.assertRaisesRegex(TypeError, "合成写入内部错误"):
            self.store.import_contents(self.caller.owner, decode_backup(self.caller.owner, self.archive), write_image=write)
        self.assertEqual(len(calls), 1)
        self.assertIsInstance(calls[0], sqlite3.Connection)
        self.assertEqual(self.count(), 0)
