"""动态片段实际文字生成只接受一次；预览、拒绝和重复调用不提前推进。"""

import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from kira_plugin_nai_studio.core.fragment_repository import FragmentRepository
from kira_plugin_nai_studio.core.fragment_service import FragmentService
from kira_plugin_nai_studio.tests import test_studio as fixtures


class FragmentGenerationEntryTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown
    finish = fixtures.PluginTests.finish
    images_event = fixtures.PluginTests.images_event

    def setup_fragments(self, mode="sequence", *, locked_index=None):
        current = self.plugin.repo.presets()
        fragment = {"id": "hair", "name": "hair", "category": "character", "model": "nai4",
                    "prompt": "old_hair", "selection_mode": mode,
                    "choices": ["red_hair, 640x384", "blue_hair, 384x640"]}
        if locked_index is not None:
            fragment["locked_index"] = locked_index
        self.plugin.repo.save_presets(current["revision"], {"presets": [], "fragments": [fragment]})
        self.plugin.plugin_cfg["nai4"]["negative_prompt"] = "red_hair, blue_hair, blurry"
        self.actual_spawn = self.plugin.worker.spawn
        self.plugin.worker.spawn = Mock()
        chooser = Mock(side_effect=[1, 0, 1, 0])
        service = FragmentService(FragmentRepository(self.plugin.repo), choose_index=chooser)
        service.prepare = Mock(wraps=service.prepare)
        self.plugin.services = replace(
            self.plugin.services, fragment_service=lambda store, **kwargs: service,
        )
        return service, chooser

    def position(self):
        with self.plugin.repo.connect() as db:
            row = db.execute("SELECT position FROM fragment_cursors WHERE id='hair'").fetchone()
            return row[0] if row else 0

    async def generate(self, batch, **kwargs):
        return await self.plugin.nai_generate(batch, prompt="a tree", preset="none", fragments=["hair"], **kwargs)

    async def test_actual_batch_has_per_image_prompt_negative_size_seed_and_original_record(self):
        service, chooser = self.setup_fragments()
        result = json.loads(await self.generate(fixtures.event(), count=2, seed=42))
        self.assertEqual(result["状态"], "已提交")
        jobs = {job["request"]["seed"]: job for job in self.plugin.repo.jobs()}
        self.assertEqual(set(jobs), {42, 43})
        self.assertEqual(jobs[42]["request"]["negative_prompt"], "blue_hair, blurry")
        self.assertEqual(jobs[43]["request"]["negative_prompt"], "red_hair, blurry")
        self.assertEqual((jobs[42]["request"]["width"], jobs[42]["request"]["height"]), (640, 384))
        self.assertEqual((jobs[43]["request"]["width"], jobs[43]["request"]["height"]), (384, 640))
        self.assertIn("red_hair", jobs[42]["request"]["prompt"])
        self.assertIn("blue_hair", jobs[43]["request"]["prompt"])
        self.assertEqual(jobs[42]["fragment_expansion"][0]["original"]["prompt"], "old_hair")
        self.assertEqual(jobs[43]["fragment_expansion"][0]["position"], 1)
        self.assertEqual(self.position(), 2)
        service.prepare.assert_called_once()
        chooser.assert_not_called()
        self.plugin.client.generate.assert_not_awaited()

    async def test_preview_has_distinct_images_without_advancing_and_submit_reuses_one_plan(self):
        service, chooser = self.setup_fragments()
        batch = fixtures.event()
        preview = json.loads(await self.generate(batch, count=2, preview=True))
        self.assertEqual(preview["状态"], "预览")
        self.assertEqual([item["尺寸"] for item in preview["逐图"]], ["640x384", "384x640"])
        self.assertEqual(self.position(), 0)
        self.assertEqual(self.plugin.repo.jobs(), [])
        await self.generate(batch, count=2)
        self.assertEqual(self.position(), 2)
        service.prepare.assert_called_once()
        chooser.assert_not_called()

    async def test_same_intent_never_samples_again_after_cursor_or_definition_changes(self):
        service, chooser = self.setup_fragments("random")
        batch = fixtures.event()
        await self.generate(batch, count=2)
        current = self.plugin.repo.presets()
        self.plugin.repo.save_presets(current["revision"], {"presets": [], "fragments": [{
            "id": "hair", "name": "hair", "category": "character", "model": "nai4", "prompt": "old_hair",
            "selection_mode": "random", "choices": ["new_hair"],
        }]})
        result = await self.generate(batch, count=2)
        self.assertIn("重复", result)
        self.assertEqual(len(self.plugin.repo.jobs()), 2)
        self.assertEqual(chooser.call_count, 2)
        service.prepare.assert_called_once()

    async def test_real_refusal_reuses_frozen_random_plan_on_explicit_retry(self):
        service, chooser = self.setup_fragments("random")
        batch = fixtures.event()
        actual = self.plugin.worker.submit
        with patch.object(self.plugin.worker, "submit", side_effect=ValueError("队列已满")):
            with self.assertRaisesRegex(ValueError, "队列"):
                await self.generate(batch, count=2)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.assertEqual(self.position(), 0)
        with patch.object(self.plugin.worker, "submit", wraps=actual):
            await self.generate(batch, count=2)
        self.assertEqual(chooser.call_count, 2)
        service.prepare.assert_called_once()
        self.assertEqual(len(self.plugin.repo.jobs()), 2)

    async def test_locked_zero_is_not_random_and_only_actual_text_is_stored(self):
        service, chooser = self.setup_fragments("locked", locked_index=0)
        await self.generate(fixtures.event(), count=2, size="512x512")
        self.assertEqual(self.position(), 0)
        for job in self.plugin.repo.jobs():
            self.assertIn("red_hair", job["request"]["prompt"])
            self.assertEqual(job["fragment_expansion"][0]["choice_index"], 0)
            self.assertEqual(job["request"]["width"], 512)
        service.prepare.assert_called_once()
        chooser.assert_not_called()

    async def test_caller_change_during_prepare_is_refused_without_any_position_or_task(self):
        service, chooser = self.setup_fragments()
        batch = fixtures.event()
        original = service.prepare
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            batch.messages[-1].sender.user_id = "another-user"
            return result
        service.prepare = Mock(side_effect=changed)
        with self.assertRaisesRegex(ValueError, "调用者|上下文|原聊天|归属"):
            await self.generate(batch, count=2)
        self.assertEqual(self.position(), 0)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_invalid_image_index_is_refused_without_silently_generating(self):
        service, chooser = self.setup_fragments()
        with self.assertRaisesRegex(ValueError, "图片序号|图片序数"):
            await self.generate(self.images_event(fixtures.PNG), count=2, image_index=2)
        service.prepare.assert_called_once()
        self.assertEqual(self.position(), 0)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_composition_failure_keeps_the_chosen_plan_without_automatic_resampling(self):
        service, chooser = self.setup_fragments("random")
        current = self.plugin.repo.presets()
        self.plugin.repo.save_presets(current["revision"], {"presets": [], "fragments": [{
            "id": "hair", "name": "hair", "category": "character", "model": "nai4", "prompt": "old_hair",
            "selection_mode": "random", "choices": ["中文一", "中文二"],
        }]})
        batch = fixtures.event()
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "中文|参数校验"):
                await self.generate(batch)
        self.assertEqual(chooser.call_count, 1)
        service.prepare.assert_called_once()
        self.assertEqual(self.position(), 0)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_actual_worker_executes_each_frozen_text_once_and_keeps_the_expansion(self):
        service, chooser = self.setup_fragments()
        self.plugin.worker.spawn = self.actual_spawn
        batch = fixtures.event()
        await self.generate(batch, count=2, seed=42)
        await self.finish()
        requests = [call.args[0] for call in self.plugin.client.generate.await_args_list]
        self.assertEqual(sorted(request.seed for request in requests), [42, 43])
        self.assertEqual({(request.width, request.height) for request in requests}, {(640, 384), (384, 640)})
        self.assertEqual(self.plugin.client.generate.await_count, 2)
        jobs = self.plugin.repo.jobs()
        self.assertTrue(all(job["state"] == "done" and job["seed"] == 7 for job in jobs))
        self.assertEqual(sorted(job["fragment_expansion"][0]["position"] for job in jobs), [0, 1])
        self.assertEqual(self.position(), 2)
        self.assertIn("重复", await self.generate(batch, count=2, seed=42))
        self.assertEqual(self.plugin.client.generate.await_count, 2)
        service.prepare.assert_called_once()
        chooser.assert_not_called()

    async def test_preview_definition_change_is_a_conflict_not_a_new_random_selection(self):
        service, chooser = self.setup_fragments("random")
        batch = fixtures.event()
        await self.generate(batch, count=2, preview=True)
        current = self.plugin.repo.presets()
        self.plugin.repo.save_presets(current["revision"], {"presets": [], "fragments": [{
            "id": "hair", "name": "hair", "category": "character", "model": "nai4", "prompt": "old_hair",
            "selection_mode": "random", "choices": ["new_hair"],
        }]})
        with self.assertRaises(ValueError):
            await self.generate(batch, count=2)
        self.assertEqual(len(self.plugin.repo.jobs()), 0)
        self.assertEqual(chooser.call_count, 2)
        service.prepare.assert_called_once()
        self.plugin.client.generate.assert_not_awaited()

    async def test_preview_cursor_change_is_a_conflict_and_does_not_accept_a_second_batch(self):
        service, chooser = self.setup_fragments()
        preview_event = fixtures.event()
        await self.generate(preview_event, count=2, preview=True)
        await self.generate(fixtures.event(), count=2)
        with self.assertRaises(ValueError):
            await self.generate(preview_event, count=2)
        self.assertEqual(len(self.plugin.repo.jobs()), 2)
        self.assertEqual(self.position(), 2)
        self.assertEqual(service.prepare.call_count, 2)
        chooser.assert_not_called()

    async def test_accepted_intent_remains_blocked_when_mode_and_current_batch_limit_change(self):
        service, chooser = self.setup_fragments("random")
        batch = fixtures.event()
        await self.generate(batch, count=2)
        current = self.plugin.repo.presets()
        self.plugin.repo.save_presets(current["revision"], {"presets": [], "fragments": [{
            "id": "hair", "name": "hair", "category": "character", "model": "nai4", "prompt": "new_fixed_hair",
        }]})
        self.plugin.plugin_cfg["queue"]["batch"] = 1
        self.assertIn("重复", await self.generate(batch, count=2))
        self.assertEqual(len(self.plugin.repo.jobs()), 2)
        self.assertEqual(chooser.call_count, 2)
        service.prepare.assert_called_once()

    async def test_refused_intent_keeps_parameters_when_current_settings_change(self):
        service, chooser = self.setup_fragments("random")
        batch = fixtures.event()
        with patch.object(self.plugin.worker, "submit", side_effect=ValueError("队列已满")):
            with self.assertRaises(ValueError):
                await self.generate(batch, count=2)
        self.plugin.plugin_cfg["nai4"]["steps"] = 12
        self.plugin.plugin_cfg["nai4"]["negative_prompt"] = "replacement_negative"
        await self.generate(batch, count=2)
        self.assertTrue(all(job["request"]["steps"] == 23 for job in self.plugin.repo.jobs()))
        self.assertTrue(all("replacement_negative" not in job["request"]["negative_prompt"] for job in self.plugin.repo.jobs()))
        self.assertEqual(chooser.call_count, 2)
        service.prepare.assert_called_once()

    async def test_eight_preview_intents_are_bounded_and_a_ninth_does_not_prepare(self):
        service, chooser = self.setup_fragments()
        batch = fixtures.event()
        for index in range(8):
            result = await self.plugin.nai_generate(batch, prompt=f"tree_{index}", preset="none", fragments=["hair"], preview=True)
            self.assertEqual(json.loads(result)["状态"], "预览")
        with self.assertRaisesRegex(ValueError, "过多"):
            await self.plugin.nai_generate(batch, prompt="tree_nine", preset="none", fragments=["hair"], preview=True)
        self.assertEqual(service.prepare.call_count, 8)
        self.assertEqual(self.position(), 0)
        self.assertEqual(self.plugin.repo.jobs(), [])
        chooser.assert_not_called()
