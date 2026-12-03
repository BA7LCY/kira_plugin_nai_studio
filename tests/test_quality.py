"""画质档位：质量词按家族分档，自定义词原样追加，越档直说。"""

import asyncio
import json
import tempfile
import unittest
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.core.domain import (
    MODEL_IDS,
    QUALITY_TAGS_BY_MODEL,
    ImageRequest,
    quality_tags,
)
from kira_plugin_nai_studio.main import NaiStudio, StudioTool


class TierTests(unittest.TestCase):
    def test_each_family_keeps_its_own_standard_words(self):
        self.assertEqual(quality_tags(MODEL_IDS["nai4"]), QUALITY_TAGS_BY_MODEL["nai4"])
        self.assertEqual(quality_tags("nai5"), QUALITY_TAGS_BY_MODEL["nai5"])

    def test_none_adds_nothing(self):
        self.assertEqual(quality_tags("nai4", "none"), "")
        self.assertEqual(quality_tags("nai5", "none"), "")

    def test_light_is_v5_only(self):
        self.assertEqual(quality_tags("nai5", "light"), "very aesthetic, amazing quality, no text")
        with self.assertRaises(ValueError) as caught:
            quality_tags("nai4", "light")
        self.assertIn("没有 light 这一档", str(caught.exception))

    def test_unknown_tier_is_rejected(self):
        with self.assertRaises(ValueError) as caught:
            quality_tags("nai5", "high")
        self.assertIn("none、standard 或 light", str(caught.exception))


class RequestTests(unittest.TestCase):
    def request(self, model="nai5", prompt="1girl"):
        return ImageRequest(model=MODEL_IDS[model], prompt=prompt)

    def test_standard_appends_the_family_words(self):
        made = NaiStudio.quality_request(self.request(), "standard")
        self.assertEqual(made.prompt, "1girl, " + QUALITY_TAGS_BY_MODEL["nai5"])
        self.assertEqual(made.quality, "standard")

    def test_light_also_tells_the_wire_which_tier(self):
        made = NaiStudio.quality_request(self.request(), "light")
        self.assertIn("amazing quality", made.prompt)
        self.assertEqual(made.quality, "light")

    def test_none_leaves_the_prompt_alone(self):
        made = NaiStudio.quality_request(self.request(), "none")
        self.assertEqual(made.prompt, "1girl")
        self.assertEqual(made.quality, "none")

    def test_custom_words_go_to_the_end_verbatim(self):
        made = NaiStudio.quality_request(self.request(), "masterpiece, best quality")
        self.assertEqual(made.prompt, "1girl, masterpiece, best quality")
        self.assertEqual(made.quality, "none")

    def test_words_already_in_the_prompt_are_not_repeated(self):
        prompt = "1girl, " + QUALITY_TAGS_BY_MODEL["nai4"]
        made = NaiStudio.quality_request(self.request("nai4", prompt), "standard")
        self.assertEqual(made.prompt, prompt)

    def test_an_empty_choice_keeps_the_preset_setting(self):
        self.assertEqual(NaiStudio.quality_request(self.request(), "").quality, "none")
        made = NaiStudio.quality_request(self.request(), None)
        self.assertEqual(made.prompt, "1girl")
        self.assertEqual(made.quality, "none")

    def test_a_non_string_is_a_plain_error(self):
        with self.assertRaises(ValueError) as caught:
            NaiStudio.quality_request(self.request(), 3)
        self.assertIn("画质要填", str(caught.exception))


class QualityFlowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        config = fixtures.defaults()
        config["nai4"]["size"] = "512x512"
        config["queue"]["batch"] = 2
        self.plugin = NaiStudio(fixtures.context(self.tmp.name), config)
        await self.plugin.initialize()
        self.plugin.client.generate = AsyncMock(
            return_value=(fixtures.PNG, "primary", None, 7)
        )
        self.plugin.repo.save_presets(
            0, {"presets": [fixtures.preset()], "defaults": {"nai4": "guaji_nai4"}}
        )

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def finish(self):
        while self.plugin.worker.tasks:
            await asyncio.gather(*list(self.plugin.worker.tasks.values()))

    async def generate(self, **kwargs):
        return await StudioTool(self.plugin, "nai_generate", "", {}).execute(
            fixtures.event(), prompt="a tree", **kwargs
        )

    def made_jobs(self):
        return [row for row in self.plugin.repo.jobs() if row["source"] != "test"]

    async def test_standard_reaches_the_request(self):
        receipt = await self.generate(quality="standard")
        self.assertIn("已提交", receipt)
        await self.finish()
        request = self.made_jobs()[0]["request"]
        self.assertIn("location, very aesthetic, masterpiece", request["prompt"])
        self.assertEqual(request["quality"], "standard")

    async def test_custom_words_reach_the_request(self):
        receipt = await self.generate(quality="sharp focus, crisp")
        self.assertIn("已提交", receipt)
        await self.finish()
        request = self.made_jobs()[0]["request"]
        self.assertTrue(request["prompt"].endswith("sharp focus, crisp"))
        self.assertEqual(request["quality"], "none")

    async def test_v45_refuses_the_light_tier(self):
        answer = json.loads(await self.generate(quality="light"))
        self.assertEqual(answer["状态"], "参数不对")
        self.assertIn("没有 light 这一档", answer["说明"])
        self.assertEqual(self.made_jobs(), [])
