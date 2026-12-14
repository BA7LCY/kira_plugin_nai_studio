"""图片组合逐图冻结，不改原文件、不重抽片段或丢失实际用途。"""

import hashlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kira_plugin_nai_studio.core.domain import DirectorReference
from kira_plugin_nai_studio.core.fragment_image_application import (
    FragmentImageSource,
    prepare_fragment_images,
)
from kira_plugin_nai_studio.core.generation_application import GenerationApplication
from kira_plugin_nai_studio.tests import test_fragment_generation_entries as text_fixtures
from kira_plugin_nai_studio.tests import test_studio as fixtures
from PIL import Image, PngImagePlugin


def metadata_picture():
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", json.dumps({"prompt": "original_subject", "uc": "original_negative", "seed": 77,
                                         "steps": 17, "scale": 6, "sampler": "k_euler",
                                         "width": 512, "height": 768}))
    result = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(result, format="PNG", pnginfo=info)
    return result.getvalue()


class FragmentImagePureTests(unittest.TestCase):
    def test_independent_dimensions_and_originals_are_kept(self):
        app = GenerationApplication()
        pictures = tuple(app.compose(requested="nai4", model="nai4", settings={}, subject="a tree", size=size)
                         for size in ("640x384", "384x640"))
        stored, normalized = {}, []
        def normalize(data, size=None):
            normalized.append((data, size))
            return repr(size).encode()
        def store(data):
            identity = hashlib.sha256(data).hexdigest()
            stored[identity] = data
            return identity
        source = FragmentImageSource(image="a" * 64)
        batch = prepare_fragment_images(pictures, source, load=lambda identity: b"original", normalize=normalize,
                                        store=store, defaults={})
        self.assertEqual([size for _, size in normalized], [(640, 384), (384, 640)])
        self.assertNotEqual(batch.pictures[0].request.reference, batch.pictures[1].request.reference)
        self.assertEqual(source.record()["image"], "a" * 64)
        source.record()["director"].append("bad")
        self.assertEqual(source.director, ())
        self.assertTrue(all(not picture.request.reference for picture in pictures))

    def test_reference_uses_and_inherited_explicit_values_stay_separate(self):
        app = GenerationApplication()
        request = app.compose(requested="nai4", model="nai4", settings={"steps": 23, "scale": 5,
                                                                      "sampler": "k_euler_ancestral"}, subject="a tree")
        source = FragmentImageSource(vibe="a" * 64, director=("a" * 64,),
                                     director_fields=(DirectorReference("character", strength=0),), inherit=True,
                                     inherited_fields=(("seed", 77), ("steps", 17), ("width", 512), ("height", 768)))
        batch = prepare_fragment_images((request,), source, load=lambda identity: b"original", normalize=lambda data: data,
                                        store=lambda data: "b" * 64, defaults={"steps": 23, "scale": 5},
                                        steps_explicit=True, vibe_strength=0, vibe_info=0)
        found = batch.pictures[0].request
        self.assertEqual((found.seed, found.steps, found.width, found.height), (77, 23, 512, 768))
        self.assertTrue(found.vibe)
        self.assertEqual((found.vibe_strength, found.vibe_info), (0, 0))
        self.assertEqual(found.reference, "")
        self.assertEqual(found.director[0].strength, 0)
        self.assertEqual(batch.vibe, "a" * 64)
        self.assertEqual(batch.director, ("b" * 64,))

    def test_invalid_source_and_lost_or_forged_picture_never_prepare(self):
        with self.assertRaises(ValueError):
            FragmentImageSource(image="../picture")
        with self.assertRaises(ValueError):
            FragmentImageSource(director=("a" * 64,), director_fields=())
        picture = GenerationApplication().compose(requested="nai4", model="nai4", settings={}, subject="a tree")
        for data in (b"", "text", b"a" * (24 * 1024 * 1024 + 1)):
            with self.subTest(kind=type(data).__name__, length=len(data)), self.assertRaises(ValueError):
                prepare_fragment_images((picture,), FragmentImageSource(image="a" * 64), load=lambda identity: data,
                                        normalize=Mock(), store=Mock(), defaults={})
        with self.assertRaises(ValueError):
            prepare_fragment_images((picture,), FragmentImageSource(image="a" * 64), load=lambda identity: b"image",
                                    normalize=lambda data, size: data, store=lambda data: "bad", defaults={})


class FragmentImageEntryTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown
    finish = fixtures.PluginTests.finish
    images_event = fixtures.PluginTests.images_event
    setup_fragments = text_fixtures.FragmentGenerationEntryTests.setup_fragments
    position = text_fixtures.FragmentGenerationEntryTests.position
    generate = text_fixtures.FragmentGenerationEntryTests.generate

    async def test_plain_attachment_is_resized_per_picture_after_one_plan(self):
        service, chooser = self.setup_fragments()
        batch = self.images_event(metadata_picture())
        await self.generate(batch, count=2, seed=42)
        jobs = sorted(self.plugin.repo.jobs(), key=lambda job: job["request"]["seed"])
        for job, size in zip(jobs, ((640, 384), (384, 640))):
            data = self.plugin.repo.reference_path(job["request"]["reference"]).read_bytes()
            with Image.open(io.BytesIO(data)) as image:
                self.assertEqual(image.size, size)
            original = self.plugin.repo.reference_path(job["source_images"]["image"]).read_bytes()
            self.assertEqual(original, metadata_picture())
        self.assertEqual(self.position(), 2)
        service.prepare.assert_called_once()
        chooser.assert_not_called()
        self.plugin.client.generate.assert_not_awaited()

    async def test_preview_and_queue_refusal_freeze_source_and_resized_requests(self):
        service, chooser = self.setup_fragments("random")
        batch = self.images_event(metadata_picture())
        preview = json.loads(await self.generate(batch, count=2, preview=True))
        self.assertEqual(self.position(), 0)
        image = batch.messages[-1].chain[1]
        actual_path = await image.to_path()
        Path(actual_path).write_bytes(fixtures.PNG)
        with patch.object(self.plugin.worker, "submit", side_effect=ValueError("queue refused")):
            with self.assertRaisesRegex(ValueError, "queue refused"):
                await self.generate(batch, count=2)
        await self.generate(batch, count=2)
        jobs = self.plugin.repo.jobs()
        self.assertEqual({f'{job["request"]["width"]}x{job["request"]["height"]}' for job in jobs},
                         {item["尺寸"] for item in preview["逐图"]})
        self.assertTrue(all(self.plugin.repo.reference_path(job["source_images"]["image"]).read_bytes()
                            == metadata_picture() for job in jobs))
        self.assertEqual(chooser.call_count, 2)
        service.prepare.assert_called_once()

    async def test_named_original_and_accepted_intent_do_not_reload_or_remove_in_use_asset(self):
        service, chooser = self.setup_fragments()
        batch = fixtures.event()
        caller = self.plugin.invocations.capture(batch).context.caller
        asset = self.plugin.asset_service.save_image(caller, metadata_picture(), "named-original")
        await self.generate(batch, count=2, asset=asset.id)
        with self.assertRaisesRegex(ValueError, "素材.*使用"):
            self.plugin.asset_service.delete_asset(caller, asset.id, expected_revision=asset.revision)
        with patch.object(self.plugin.asset_service, "resolve_asset", side_effect=AssertionError("不能重读已接受来源")):
            self.assertIn("重复", await self.generate(batch, count=2, asset=asset.id))
        self.assertEqual(len(self.plugin.repo.jobs()), 2)
        self.assertEqual(self.plugin.asset_service.get_asset(caller, asset.id), asset)
        service.prepare.assert_called_once()
        chooser.assert_not_called()

    async def test_vibe_director_and_inherit_are_not_turned_into_init_images(self):
        service, chooser = self.setup_fragments()
        batch = self.images_event(metadata_picture())
        await self.generate(batch, count=2, vibe=True, vibe_strength=0, vibe_info=0,
                            director=[{"image_index": 1, "description": "character", "strength": 0}], inherit=True)
        jobs = sorted(self.plugin.repo.jobs(), key=lambda job: job["request"]["seed"])
        self.assertEqual([job["request"]["seed"] for job in jobs], [77, 78])
        for job in jobs:
            self.assertEqual(job["request"]["reference"], "")
            self.assertTrue(job["request"]["vibe"])
            self.assertEqual(job["request"]["vibe_strength"], 0)
            self.assertEqual(job["request"]["steps"], 17)
            self.assertEqual(len(job["director"]), 1)
            self.assertEqual(self.plugin.repo.reference_path(job["vibe"][0]).read_bytes(), metadata_picture())
        service.prepare.assert_called_once()
        chooser.assert_not_called()

    async def test_edit_inherits_from_raw_metadata_then_resizes_without_overwriting_explicit_fields(self):
        service, chooser = self.setup_fragments()
        batch = self.images_event(metadata_picture())
        await self.plugin.nai_edit(batch, prompt="a tree", preset="none", fragments=["hair"],
                                   count=2, inherit=True, size="512x512", seed=42, steps=12)
        for job in self.plugin.repo.jobs():
            self.assertIn(job["request"]["seed"], (42, 43))
            self.assertEqual(job["request"]["steps"], 12)
            self.assertEqual(job["request"]["scale"], 6)
            with Image.open(self.plugin.repo.reference_path(job["request"]["reference"])) as image:
                self.assertEqual(image.size, (512, 512))
        service.prepare.assert_called_once()
        chooser.assert_not_called()

    async def test_original_sources_remain_protected_until_tasks_are_removed(self):
        self.setup_fragments()
        batch = self.images_event(metadata_picture())
        await self.generate(batch, count=2)
        identities = [job["id"] for job in self.plugin.repo.jobs()]
        original = self.plugin.repo.jobs()[0]["source_images"]["image"]
        self.assertIn(original, self.plugin.repo.live_references())
        self.plugin.repo.purge_orphan_references(0)
        self.assertTrue(self.plugin.repo.reference_path(original).exists())
        self.plugin.repo.delete_tasks(identities)
        self.assertNotIn(original, self.plugin.repo.live_references())

    async def test_actual_worker_receives_each_resized_image_and_reference_bytes_once(self):
        service, chooser = self.setup_fragments()
        self.plugin.worker.spawn = self.actual_spawn
        batch = self.images_event(metadata_picture())
        await self.generate(batch, count=2, seed=42)
        await self.finish()
        self.assertEqual(self.plugin.client.generate.await_count, 2)
        for call in self.plugin.client.generate.await_args_list:
            request, data = call.args[:2]
            with Image.open(io.BytesIO(data)) as image:
                self.assertEqual(image.size, (request.width, request.height))
        self.assertIn("重复", await self.generate(batch, count=2, seed=42))
        self.assertEqual(self.plugin.client.generate.await_count, 2)
        service.prepare.assert_called_once()
        chooser.assert_not_called()

    async def test_changed_cached_original_is_refused_without_any_resampling(self):
        service, chooser = self.setup_fragments("random")
        batch = self.images_event(metadata_picture())
        await self.generate(batch, count=2, preview=True)
        prepared = next(iter(self.plugin.extra(batch)["nai_fragment_prepared"].values()))
        self.plugin.repo.reference_path(prepared[2].source.image).write_bytes(fixtures.PNG)
        with self.assertRaisesRegex(ValueError, "原件已改变"):
            await self.generate(batch, count=2)
        self.assertEqual(self.position(), 0)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.assertEqual(chooser.call_count, 2)
        service.prepare.assert_called_once()
        self.plugin.client.generate.assert_not_awaited()

    async def test_explicit_random_zero_is_not_replaced_by_inherited_seed(self):
        service, chooser = self.setup_fragments()
        await self.generate(self.images_event(metadata_picture()), count=2, inherit=True, seed=0)
        self.assertEqual({job["request"]["seed"] for job in self.plugin.repo.jobs()}, {0})
        self.assertTrue(all(not job["request"]["reference"] for job in self.plugin.repo.jobs()))
        self.assertTrue(all(job["source_images"]["parameters"] for job in self.plugin.repo.jobs()))
        service.prepare.assert_called_once()
        chooser.assert_not_called()

    async def test_missing_seed_and_no_inline_size_use_original_metadata(self):
        service, chooser = self.setup_fragments()
        self.plugin.plugin_cfg["nai4"]["size"] = "832x1216"
        current = self.plugin.repo.presets()
        row = {**current["fragments"][0], "choices": ["red_hair", "blue_hair"]}
        self.plugin.repo.save_presets(current["revision"], {**current, "fragments": [row]})
        await self.generate(self.images_event(metadata_picture()), count=2, inherit=True)
        self.assertEqual({job["request"]["seed"] for job in self.plugin.repo.jobs()}, {77, 78})
        self.assertTrue(all((job["request"]["width"], job["request"]["height"]) == (512, 768)
                            for job in self.plugin.repo.jobs()))
        service.prepare.assert_called_once()
        chooser.assert_not_called()

    async def test_inherit_uses_configured_model_defaults_not_schema_defaults(self):
        service, chooser = self.setup_fragments()
        # 用户把 nai4 默认值改离 schema 默认：继承判定必须看当前配置，
        # 否则 steps/scale/sampler/size 会被误判为“已显式指定”而不继承。
        self.plugin.plugin_cfg["nai4"].update(
            {"steps": 20, "scale": 7, "sampler": "k_dpmpp_2m"}
        )
        await self.generate(self.images_event(metadata_picture()), count=2, inherit=True)
        jobs = self.plugin.repo.jobs()
        self.assertEqual({job["request"]["steps"] for job in jobs}, {17})
        self.assertEqual({job["request"]["scale"] for job in jobs}, {6})
        self.assertEqual({job["request"]["sampler"] for job in jobs}, {"k_euler"})

    async def test_named_vibe_and_director_use_frozen_originals_without_init_image(self):
        service, chooser = self.setup_fragments()
        first, second = fixtures.event(), fixtures.event()
        caller = self.plugin.invocations.capture(first).context.caller
        asset = self.plugin.asset_service.save_image(caller, metadata_picture(), "style", mode="vibe")
        await self.generate(first, asset=asset.id)
        await self.generate(second, asset=asset.id, asset_mode="director")
        jobs = self.plugin.repo.jobs()
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(not job["request"]["reference"] for job in jobs))
        self.assertEqual(sum(bool(job["vibe"]) for job in jobs), 1)
        self.assertEqual(sum(len(job["director"]) for job in jobs), 1)
        self.assertEqual(service.prepare.call_count, 2)
        chooser.assert_not_called()
        self.plugin.client.generate.assert_not_awaited()

    async def test_download_caller_change_is_refused_before_any_task(self):
        service, chooser = self.setup_fragments()
        batch = self.images_event(metadata_picture())
        image = batch.messages[-1].chain[1]
        original = image.to_path
        async def changed():
            path = await original()
            batch.messages[-1].sender.user_id = "changed-user"
            return path
        with patch.object(image, "to_path", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "调用者|上下文"):
                await self.generate(batch, count=2)
        self.assertEqual(self.position(), 0)
        self.assertEqual(self.plugin.repo.jobs(), [])
        service.prepare.assert_called_once()
        chooser.assert_not_called()
        self.plugin.client.generate.assert_not_awaited()

    async def test_named_read_caller_change_is_refused_before_preparation(self):
        service, chooser = self.setup_fragments()
        batch = fixtures.event()
        caller = self.plugin.invocations.capture(batch).context.caller
        asset = self.plugin.asset_service.save_image(caller, metadata_picture(), "changed-source")
        original = self.plugin.asset_service.read_image
        def changed(*args, **kwargs):
            found = original(*args, **kwargs)
            batch.messages[-1].sender.user_id = "changed-user"
            return found
        with patch.object(self.plugin.asset_service, "read_image", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "调用者|上下文|变化"):
                await self.generate(batch, count=2, asset=asset.id)
        service.prepare.assert_not_called()
        chooser.assert_not_called()
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
