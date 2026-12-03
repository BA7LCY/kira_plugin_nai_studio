"""明确换组合与普通重画只接受一次，保留原始选择而不隐式再抽。"""

import copy
import json
import unittest
from unittest.mock import patch

from kira_plugin_nai_studio.core.search import handle
from kira_plugin_nai_studio.tests import test_fragment_generation_entries as fragments
from kira_plugin_nai_studio.tests import test_studio as fixtures


class FragmentRecombinationTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown
    finish = fixtures.PluginTests.finish
    images_event = fixtures.PluginTests.images_event
    setup_fragments = fragments.FragmentGenerationEntryTests.setup_fragments
    position = fragments.FragmentGenerationEntryTests.position
    generate = fragments.FragmentGenerationEntryTests.generate

    async def test_explicit_new_combination_has_a_distinct_intent_but_repetition_does_not_resample(self):
        service, chooser = self.setup_fragments("random")
        event = fixtures.event()
        await self.generate(event, seed=42)
        original = copy.deepcopy(self.plugin.repo.jobs()[0])
        await self.generate(event, seed=42, new_combination=True)
        jobs = self.plugin.repo.jobs()
        self.assertEqual(len(jobs), 2)
        self.assertEqual(sorted(row["fragment_expansion"][0]["choice_index"] for row in jobs), [0, 1])
        self.assertEqual(service.prepare.call_count, 2)
        self.assertEqual(chooser.call_count, 2)
        self.assertIn("重复", await self.generate(event, seed=42, new_combination=True))
        self.assertIn("重复", await self.generate(event, seed=42))
        self.assertEqual(service.prepare.call_count, 2)
        self.assertEqual(self.plugin.repo.job(original["id"], original["owner"]), original)
        self.plugin.client.generate.assert_not_awaited()

    async def test_new_combination_preview_and_submission_share_one_plan_and_atomic_position(self):
        service, chooser = self.setup_fragments()
        event = fixtures.event()
        await self.generate(event)
        self.assertEqual(self.position(), 1)
        value = json.loads(await self.generate(event, new_combination=True, preview=True))
        self.assertEqual(value["状态"], "预览")
        self.assertIn("blue_hair", value["正向"])
        self.assertEqual(self.position(), 1)
        await self.generate(event, new_combination=True)
        self.assertEqual(self.position(), 2)
        self.assertEqual(service.prepare.call_count, 2)
        chooser.assert_not_called()
        self.assertIn("重复", await self.generate(event, new_combination=True))
        self.assertEqual(self.position(), 2)

    async def test_rejected_new_combination_reuses_its_original_random_result(self):
        service, chooser = self.setup_fragments("random")
        event = fixtures.event()
        await self.generate(event)
        with patch.object(self.plugin.worker, "submit", side_effect=ValueError("队列已满")):
            with self.assertRaisesRegex(ValueError, "队列"):
                await self.generate(event, new_combination=True)
        await self.generate(event, new_combination=True)
        self.assertEqual(len(self.plugin.repo.jobs()), 2)
        self.assertEqual(service.prepare.call_count, 2)
        self.assertEqual(chooser.call_count, 2)

    async def test_only_a_real_boolean_can_enable_new_combination(self):
        service, chooser = self.setup_fragments("random")
        for value in ("true", 1, None, []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "布尔"):
                await self.generate(fixtures.event(), new_combination=value)
        service.prepare.assert_not_called()
        chooser.assert_not_called()
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_fixed_locked_and_absent_fragments_are_not_randomized(self):
        for mode, lock in (("fixed", None), ("locked", 0)):
            service, chooser = self.setup_fragments(mode, locked_index=lock)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "顺序|随机|组合"):
                await self.generate(fixtures.event(), new_combination=True)
            service.prepare.assert_not_called()
            chooser.assert_not_called()
        with self.assertRaisesRegex(ValueError, "片段|组合"):
            await self.plugin.nai_generate(fixtures.event(), prompt="a tree", preset="none", new_combination=True)
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_new_combination_with_an_image_keeps_each_original_and_actual_input(self):
        service, chooser = self.setup_fragments("random")
        event = self.images_event(fixtures.PNG)
        await self.generate(event, size="512x512")
        original = copy.deepcopy(self.plugin.repo.jobs()[0])
        await self.generate(event, size="512x512", new_combination=True)
        jobs = self.plugin.repo.jobs()
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(row["request"]["reference"] for row in jobs))
        self.assertEqual({row["source_images"]["image"] for row in jobs}, {original["source_images"]["image"]})
        self.assertEqual(self.plugin.repo.job(original["id"], original["owner"]), original)
        self.assertEqual(service.prepare.call_count, 2)
        self.assertEqual(chooser.call_count, 2)

    async def test_ordinary_gallery_roll_preserves_the_original_and_expanded_choice_without_resampling(self):
        service, chooser = self.setup_fragments("random")
        self.plugin.worker.spawn = self.actual_spawn
        event = fixtures.event()
        await self.generate(event, seed=42)
        await self.finish()
        original = copy.deepcopy(self.plugin.repo.jobs()[0])
        await self.plugin.nai_reroll(fixtures.event(), image=handle(original["id"]), count=2)
        await self.finish()
        rolled = [row for row in self.plugin.repo.jobs() if row["id"] != original["id"]]
        self.assertEqual(len(rolled), 2)
        self.assertTrue(all(row["request"]["prompt"] == original["request"]["prompt"] for row in rolled))
        self.assertTrue(all(row["fragment_expansion"] == original["fragment_expansion"] for row in rolled))
        self.assertTrue(all(row["seed"] == 7 and row["state"] == "done" for row in rolled))
        self.assertEqual(self.plugin.client.generate.await_count, 3)
        service.prepare.assert_called_once()
        chooser.assert_called_once()
        self.assertEqual(self.plugin.repo.job(original["id"], original["owner"]), original)

    async def test_latest_roll_keeps_the_choice_paired_with_the_latest_actual_request(self):
        service, chooser = self.setup_fragments("random")
        self.plugin.worker.spawn = self.actual_spawn
        await self.generate(fixtures.event(), seed=42)
        await self.finish()
        original = copy.deepcopy(self.plugin.repo.jobs()[0])
        await self.plugin.nai_reroll(fixtures.event())
        await self.finish()
        rolled = [row for row in self.plugin.repo.jobs() if row["id"] != original["id"]]
        self.assertEqual(len(rolled), 1)
        self.assertEqual(rolled[0]["request"]["prompt"], original["request"]["prompt"])
        self.assertEqual(rolled[0]["fragment_expansion"], original["fragment_expansion"])
        service.prepare.assert_called_once()
        chooser.assert_called_once()

    async def test_accepted_new_combination_stays_blocked_after_modes_and_limits_change(self):
        service, chooser = self.setup_fragments("random")
        event = fixtures.event()
        await self.generate(event, count=2, new_combination=True)
        current = self.plugin.repo.presets()
        self.plugin.repo.save_presets(current["revision"], {"presets": [], "fragments": [{
            "id": "hair", "name": "hair", "category": "character", "model": "nai4", "prompt": "new_fixed",
        }]})
        self.plugin.plugin_cfg["queue"]["batch"] = 1
        self.assertIn("重复", await self.generate(event, count=2, new_combination=True))
        self.assertEqual(len(self.plugin.repo.jobs()), 2)
        service.prepare.assert_called_once()
        self.assertEqual(chooser.call_count, 2)
