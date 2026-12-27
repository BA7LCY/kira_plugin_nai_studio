"""传输存储与流式预设路径的合成数据测试。"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.asset_service import AssetService
from kira_plugin_nai_studio.core.backup_format import (
    BackupContents,
    BackupLimits,
    decode_backup,
    decode_backup_file_stream,
    encode_backup_v2,
    encode_backup_v2_stream,
)
from kira_plugin_nai_studio.core.backup_repository import BackupRepository
from kira_plugin_nai_studio.core.backup_service import BackupService
from kira_plugin_nai_studio.core.client import image_size, verify_image
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.preset_stream import read_preset_document, write_preset_document
from kira_plugin_nai_studio.core.recipe_repository import RecipeRepository
from kira_plugin_nai_studio.core.recipe_service import RecipeService
from kira_plugin_nai_studio.core.recipes import RecipeInputs
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.transfer_store import TransferStore
from kira_plugin_nai_studio.tests.test_backup_v2 import (
    OWNER as BACKUP_OWNER,
)
from kira_plugin_nai_studio.tests.test_backup_v2 import (
    contents as backup_contents,
)
from kira_plugin_nai_studio.tests.test_gallery_backup import ADMIN, add_picture, image_bytes


def preset(index, **changes):
    value = {
        "id": f"style_{index}", "name": f"Style {index}", "model": "nai4",
        "artist_prompt": f"artist {index}, best quality", "negative_prompt": "lowres",
        "preview_prompt": "a river", "preview_size": "832x1216",
        "description": f"style {index}", "favorite": False, "shared": False,
        "default_only": False, "append_quality": False,
    }
    value.update(changes)
    return value


def fragment(index, **changes):
    value = {
        "id": f"fragment_{index}", "name": f"Fragment {index}", "category": "character",
        "prompt": f"accent {index}, white shirt", "description": f"fragment {index}",
        "model": "nai4", "favorite": False, "shared": False,
    }
    value.update(changes)
    return value


class GuardedReader(io.BytesIO):
    def read(self, size=-1):
        if size is None or size < 0 or size > 1024 * 1024:
            raise AssertionError("流式解析不应整包读取")
        return super().read(size)


class TransferStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = TransferStore(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def write_chunk(self, identity, index, data):
        temp = self.store.upload_chunk_temp(identity, index)
        temp.write_bytes(data)
        return temp

    def test_out_of_order_duplicate_digest_and_commit_recovery(self):
        data = bytes(range(256)) * 1024
        size, chunk = len(data), 64 * 1024
        created = self.store.create_upload("owner", "presets", "large.json", size, chunk_size=chunk)
        identity = created["id"]
        chunks = [data[start:start + chunk] for start in range(0, size, chunk)]
        self.assertEqual(created["chunks"], 4)

        second = chunks[2]
        status = self.store.merge_chunk(
            identity, 2, self.write_chunk(identity, 2, second),
            chunk_sha256=hashlib.sha256(second).hexdigest(),
        )
        self.assertEqual(status["completed"], [2])
        self.assertEqual(status["next"], 0)
        self.assertEqual(status["state"], "uploading")
        repeated = self.store.merge_chunk(
            identity, 2, self.write_chunk(identity, 2, second),
            chunk_sha256=hashlib.sha256(second).hexdigest(),
        )
        self.assertEqual(repeated["completed"], [2])
        self.assertEqual(repeated["uploaded_bytes"], len(second))

        bad = self.write_chunk(identity, 1, chunks[1])
        with self.assertRaises(ValueError):
            self.store.merge_chunk(identity, 1, bad, chunk_sha256="0" * 64)
        self.assertFalse(bad.exists())
        for index in (1, 0, 3):
            self.store.merge_chunk(
                identity, index, self.write_chunk(identity, index, chunks[index]),
                chunk_sha256=hashlib.sha256(chunks[index]).hexdigest(),
            )
        ready = self.store.upload_meta(identity)
        self.assertEqual(ready["state"], "ready")
        self.assertEqual(self.store.upload_status(ready)["uploaded_bytes"], size)
        self.assertEqual(self.store.upload_file(identity).read_bytes(), data)

        self.store.mark_upload_committing(identity)
        recovered = TransferStore(self.root).upload_meta(identity)
        self.assertEqual(recovered["state"], "failed")
        self.assertIn("确认导入结果", recovered["error"])

        other = self.store.create_upload("owner", "presets", "other.bin", len(data), chunk_size=chunk)
        for index, part in enumerate(chunks):
            self.store.merge_chunk(other["id"], index, self.write_chunk(other["id"], index, part))
        self.store.mark_upload_committing(other["id"])
        self.store.mark_upload_committed(other["id"], {"revision": 7, "presets": 3})
        self.assertFalse((self.store.uploads_dir / other["id"] / "data.bin").exists())
        committed = TransferStore(self.root).upload_meta(other["id"])
        self.assertEqual(committed["state"], "committed")
        self.assertEqual(committed["result"], {"revision": 7, "presets": 3})

    def test_export_recovery_artifact_and_cleanup(self):
        created = self.store.create_export("owner", "presets", "export.zip", {"ids": ["a"]})
        identity = created["id"]
        part = self.store.export_build_path(identity)
        part.write_bytes(b"abc")
        self.store.mark_export_running(identity)
        running = self.store.export_status(self.store.export_meta(identity))
        self.assertEqual(running["built_bytes"], 3)
        recovered = TransferStore(self.root)
        queued = recovered.export_meta(identity)
        self.assertEqual(queued["state"], "queued")
        recovered.mark_export_running(identity)
        done = recovered.mark_export_completed(
            identity, 3, hashlib.sha256(b"abc").hexdigest(), '"abc-3"', {"items": 1}
        )
        self.assertEqual(done["state"], "completed")
        self.assertFalse(part.exists())
        self.assertEqual(recovered.export_artifact_path(identity).read_bytes(), b"abc")
        self.assertEqual(done["result"], {"items": 1})

        expiring = TransferStore(self.root, ttl=-1)
        old = expiring.create_export("owner", "presets", "old.zip", {})
        upload = expiring.create_upload("owner", "presets", "old.json", 4)
        self.assertGreaterEqual(expiring.cleanup(), 2)
        self.assertFalse((expiring.exports_dir / old["id"]).exists())
        self.assertFalse((expiring.uploads_dir / upload["id"]).exists())


class PresetStreamTests(unittest.TestCase):
    def test_streaming_reader_bom_unknown_fields_and_roundtrip(self):
        document = {
            "presets": [preset(1), preset(2)],
            "fragments": [fragment(1)],
            "defaults": {"nai4": "style_1"},
            "extra": "x" * 4096,
        }
        raw = b"\xef\xbb\xbf" + json.dumps(document, ensure_ascii=False).encode("utf-8")
        entries = []
        defaults = read_preset_document(GuardedReader(raw), lambda kind, value: entries.append((kind, value)))
        self.assertEqual(defaults, {"nai4": "style_1"})
        self.assertEqual([kind for kind, _ in entries], ["presets", "presets", "fragments"])
        self.assertEqual(entries[0][1]["name"], "Style 1")

        out = io.BytesIO()
        write_preset_document(out, document["presets"], document["fragments"], document["defaults"])
        again = []
        defaults = read_preset_document(GuardedReader(out.getvalue()), lambda kind, value: again.append((kind, value)))
        self.assertEqual(defaults, document["defaults"])
        self.assertEqual([value for _, value in again], document["presets"] + document["fragments"])

    def test_streaming_reader_rejects_truncated_or_oversized_documents(self):
        with self.assertRaises(ValueError):
            read_preset_document(io.BytesIO(b'{"presets":[{"id":"a"'), lambda *_: None)
        with self.assertRaises(ValueError):
            read_preset_document(io.BytesIO(b'{"presets":[]} trailing'), lambda *_: None)
        with self.assertRaises(ValueError):
            read_preset_document(io.BytesIO(b'{"presets":[]}'), lambda *_: None, max_bytes=4)


class RepositoryStreamingImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.repo = Repository(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def test_stream_import_fills_models_defaults_and_order(self):
        incoming = [preset(1), preset(2, model=None)]
        data = json.dumps({
            "presets": incoming, "fragments": [fragment(1)],
            "defaults": {"nai4": "style_1"},
        }, ensure_ascii=False).encode("utf-8")
        result = self.repo.import_preset_stream(io.BytesIO(data), default_model="nai4")
        self.assertEqual(result["added_presets"], 2)
        self.assertEqual(result["added_fragments"], 1)
        document = self.repo.document()
        self.assertEqual(document["defaults"]["nai4"], "style_1")
        by_id = {item["id"]: item for item in document["presets"]}
        self.assertEqual(by_id["style_2"]["model"], "nai4")
        self.assertEqual([item["id"] for item in self.repo.iter_preset_rows("presets")],
                         ["style_1", "style_2"])
        self.assertEqual([item["id"] for item in self.repo.iter_preset_rows("presets", ["style_2"])],
                         ["style_2"])

    def test_stream_import_rolls_back_after_flushed_rows_on_duplicate_id(self):
        before = {item["id"] for item in self.repo.document()["presets"]}
        incoming = [preset(index) for index in range(130)] + [preset(0)]
        with self.assertRaises(ValueError):
            self.repo.import_preset_stream(io.BytesIO(json.dumps({"presets": incoming}).encode("utf-8")))
        after = {item["id"] for item in self.repo.document()["presets"]}
        self.assertEqual(after, before)

    def test_stream_import_remaps_ids_and_names_on_append(self):
        seed = json.dumps({"presets": [preset(1, id="same", name="Same")]}).encode("utf-8")
        self.repo.import_preset_stream(io.BytesIO(seed))
        incoming = json.dumps({"presets": [preset(2, id="same", name="Same")]}).encode("utf-8")
        result = self.repo.import_preset_stream(io.BytesIO(incoming))
        self.assertEqual(result["added_presets"], 1)
        rows = [item for item in self.repo.document()["presets"] if item["model"] == "nai4"]
        same_name = [item for item in rows if item["name"].startswith("Same")]
        self.assertEqual(len(same_name), 2)
        self.assertNotEqual(same_name[0]["id"], same_name[1]["id"])
        self.assertEqual(sorted(item["name"] for item in same_name), ["Same", "Same (2)"])

    def test_stream_import_replace_removes_old_rows(self):
        old = json.dumps({"presets": [preset(1, id="old")]}).encode("utf-8")
        self.repo.import_preset_stream(io.BytesIO(old))
        new = json.dumps({"presets": [preset(2, id="new")], "defaults": {"nai4": "new"}}).encode("utf-8")
        result = self.repo.import_preset_stream(io.BytesIO(new), replace=True)
        self.assertEqual(result["added_presets"], 1)
        ids = {item["id"] for item in self.repo.document()["presets"]}
        self.assertIn("new", ids)
        self.assertNotIn("old", ids)


class BackupPresets:
    def __init__(self, repo):
        self.repo = repo

    def read(self):
        return self.repo.presets()

    def export_entries(self):
        return self.repo.backup_preset_entries()

    def iter_export_entries(self):
        for kind in ("presets", "fragments"):
            for row in self.repo.iter_preset_rows(kind):
                yield {**row, "kind": kind}

    def merge_stream(self, records, *, limit):
        return self.repo.merge_backup_presets(records, limit=limit)

    def save(self, document):
        return self.repo.save_presets(document)


def backup_system(path):
    repo = Repository(path)
    service = BackupService(
        BackupRepository(repo.connect), repo,
        validate_image=verify_image, image_dimensions=image_size,
        presets=BackupPresets(repo), gallery=repo, gallery_actor=lambda: ADMIN,
    )
    return repo, service


class BackupStreamCompatibilityTests(unittest.TestCase):
    def test_streaming_encoder_roundtrips_with_both_decoders_and_limits_zip_trailer(self):
        source = backup_contents()
        output = io.BytesIO()
        size = encode_backup_v2_stream(
            BACKUP_OWNER, assets=source.assets, recipes=source.recipes, presets=source.presets,
            settings=source.settings, connections=source.connections, gallery=source.gallery, output=output,
        )
        data = output.getvalue()
        self.assertEqual(size, len(data))
        self.assertEqual(decode_backup(BACKUP_OWNER, data), source)

        with io.BytesIO(data) as archive_source, tempfile.TemporaryFile() as staging:
            staged = decode_backup_file_stream(BACKUP_OWNER, archive_source, staging)
            try:
                self.assertEqual(staged.counts(), {"assets": 1, "recipes": 1, "presets": 1, "gallery": 0})
                self.assertEqual([(asset, blob.read()) for asset, blob in staged.iter_assets()], list(source.assets))
                self.assertEqual(list(staged.iter_recipes()), list(source.recipes))
                self.assertEqual(list(staged.iter_presets()), list(source.presets))
                self.assertEqual(staged.settings, source.settings)
                self.assertEqual(tuple(staged.connections), source.connections)
            finally:
                staged.close()

        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            start_dir = archive.start_dir
        self.assertLess(start_dir, len(data))
        for limit in (start_dir, start_dir + 1, len(data) - 1):
            with tempfile.TemporaryFile() as truncated:
                with self.assertRaisesRegex(ValueError, "大小限制"):
                    encode_backup_v2_stream(
                        BACKUP_OWNER, assets=source.assets, recipes=source.recipes, presets=source.presets,
                        settings=source.settings, connections=source.connections, gallery=source.gallery,
                        limits=replace(BackupLimits(), archive_bytes=limit), output=truncated,
                    )
        with tempfile.TemporaryFile() as exact:
            self.assertEqual(encode_backup_v2_stream(
                BACKUP_OWNER, assets=source.assets, recipes=source.recipes, presets=source.presets,
                settings=source.settings, connections=source.connections, gallery=source.gallery,
                limits=replace(BackupLimits(), archive_bytes=len(data)), output=exact,
            ), len(data))

    def test_streaming_decoder_does_not_count_presets_against_entry_limit(self):
        presets = tuple({"id": f"p{index}", "name": f"P{index}", "model": "nai4"} for index in range(5))
        data = encode_backup_v2(
            BACKUP_OWNER, BackupContents((), (), presets),
            limits=BackupLimits(section_items=10),
        )
        with io.BytesIO(data) as archive_source, tempfile.TemporaryFile() as staging:
            staged = decode_backup_file_stream(
                BACKUP_OWNER, archive_source, staging,
                limits=replace(BackupLimits(section_items=10), entries=2),
            )
            try:
                self.assertEqual(staged.counts()["presets"], 5)
                self.assertEqual(list(staged.iter_presets()), list(presets))
            finally:
                staged.close()


class BackupStreamingServiceTests(unittest.TestCase):
    def test_real_library_export_import_and_skip_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            source_repo, source_service = backup_system(Path(temp) / "source")
            source_repo.import_preset_stream(io.BytesIO(json.dumps({
                "presets": [preset(1, id="backup_style", name="Backup Style")],
                "fragments": [fragment(1, id="backup_fragment", name="Backup Fragment")],
            }).encode("utf-8")))
            pictures = AssetService(
                AssetRepository(source_repo.connect), source_repo,
                validate_image=verify_image, image_dimensions=image_size,
            )
            asset = pictures.save_image(ADMIN, image_bytes(), "source image")
            recipes = RecipeService(
                RecipeRepository(source_repo.connect, clock=lambda: 200.0), pictures,
                identity_factory=lambda: "plan",
            )
            recipes.save(
                ADMIN, "Full plan", asdict(ImageRequest("nai4c", "a tree")),
                inputs=RecipeInputs(image=asset.id),
            )
            add_picture(source_repo, ADMIN.owner)
            sections = ("assets", "recipes", "presets", "gallery")
            self.assertTrue(source_service._can_stream_export(sections))

            target_repo, target_service = backup_system(Path(temp) / "target")
            self.assertTrue(target_service._can_stream_import())
            with tempfile.TemporaryFile() as archive:
                exported = source_service.export_to(ADMIN, archive, sections=sections, stream=True)
                self.assertEqual(exported, archive.seek(0, io.SEEK_END))
                archive.seek(0)
                outcome = target_service.import_file(ADMIN, archive)
                record = outcome.record()
            self.assertEqual((record["assets"], record["recipes"], record["gallery"]), (1, 1, 1))
            self.assertEqual(len(record["asset_ids"]), 1)
            self.assertEqual(len(record["recipe_ids"]), 1)
            self.assertEqual(len(record["gallery_ids"]), 1)
            self.assertEqual(record["presets"]["added"], 2)
            self.assertEqual(record["presets"]["skipped"], 0)
            self.assertEqual({item["owner"] for item in target_repo.gallery_items()}, {ADMIN.owner})
            self.assertEqual(len(target_repo.gallery_items()), 1)
            names = {item["name"] for item in target_repo.document()["presets"]}
            self.assertEqual(names, {"Backup Style"})
            self.assertEqual({item["name"] for item in target_repo.document()["fragments"]},
                             {"Backup Fragment"})

            before = target_repo.document()["revision"]
            merged = target_repo.merge_backup_presets(source_repo.backup_preset_entries())
            self.assertEqual((merged["added"], merged["skipped"]), (0, 2))
            self.assertEqual(merged["revision"], before)
            self.assertEqual(target_repo.document()["revision"], before)

    def test_merge_conflicts_rename_and_increment_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Repository(Path(temp))
            repo.import_preset_stream(io.BytesIO(json.dumps({
                "presets": [preset(1, id="same", name="Same")],
            }).encode("utf-8")))
            before = repo.document()["revision"]
            merged = repo.merge_backup_presets([{"kind": "presets", **preset(2, id="same", name="Other")}])
            self.assertEqual((merged["added"], merged["renamed"], merged["skipped"]), (1, 1, 0))
            self.assertEqual(merged["revision"], before + 1)
            rows = repo.document()["presets"]
            self.assertEqual({item["name"] for item in rows}, {"Same", "Other"})
            self.assertNotEqual(next(item["id"] for item in rows if item["name"] == "Other"), "same")
            merged = repo.merge_backup_presets([{"kind": "presets", **preset(3, id="fresh", name="Other")}])
            self.assertEqual(merged["added"], 1)
            rows = repo.document()["presets"]
            self.assertEqual(sorted(item["name"] for item in rows), ["Other", "Other (2)", "Same"])


if __name__ == "__main__":
    unittest.main()
