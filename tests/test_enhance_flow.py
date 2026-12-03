"""增强放大接到生成入口后：按底图真实像素定目标尺寸，开关默认关。"""

import asyncio
import io
import json
import tempfile
import unittest
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.core import search
from kira_plugin_nai_studio.main import NaiStudio, StudioTool
from PIL import Image as PILImage


def base_picture(size=(832, 1216)):
    buffer = io.BytesIO()
    PILImage.new("RGB", size, "#556677").save(buffer, "PNG")
    return buffer.getvalue()


class EnhanceFlowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = None
        self.plugin = None

    async def asyncTearDown(self):
        if self.plugin is not None:
            await self.plugin.terminate()
        if self.tmp is not None:
            self.tmp.cleanup()

    async def start(self, *, enhance):
        self.tmp = tempfile.TemporaryDirectory()
        config = fixtures.defaults()
        config["nai4"]["size"] = "512x512"
        config["queue"]["batch"] = 2
        config["access"]["enhance"] = enhance
        self.plugin = NaiStudio(fixtures.context(self.tmp.name), config)
        await self.plugin.initialize()
        self.plugin.client.generate = AsyncMock(
            return_value=(fixtures.PNG, "primary", None, 7)
        )
        self.plugin.repo.save_presets(
            0, {"presets": [fixtures.preset()], "defaults": {"nai4": "guaji_nai4"}}
        )

    async def finish(self):
        while self.plugin.worker.tasks:
            await asyncio.gather(*list(self.plugin.worker.tasks.values()))

    def gallery_picture(self, data):
        job = self.plugin.repo.add_finished(
            {
                "owner": self.plugin.owner(fixtures.event()),
                "sid": fixtures.event().sid,
                "batch": "",
                "count": 1,
                "request": {},
                "source": "test",
                "artist": "",
                "raw": True,
                "preview": "",
                "target": "",
                "provider": "",
                "derived_from": "",
            }
        )
        self.plugin.repo.write_image(job["id"], data)
        return search.handle(job["id"])

    async def generate(self, **kwargs):
        return await StudioTool(self.plugin, "nai_generate", "", {}).execute(
            fixtures.event(), **kwargs
        )

    def made_jobs(self):
        return [row for row in self.plugin.repo.jobs() if row["source"] != "test"]

    async def test_the_plan_follows_the_picture_not_the_preset_size(self):
        await self.start(enhance=True)
        identity = self.gallery_picture(base_picture())
        receipt = await self.generate(prompt="a white cat", image=identity, enhance=3)
        self.assertIn("已提交", receipt)
        await self.finish()
        jobs = self.made_jobs()
        self.assertEqual(len(jobs), 1)
        request = jobs[0]["request"]
        self.assertEqual((request["width"], request["height"]), (1216, 1792))
        self.assertEqual(request["enhance"], 3)
        self.assertTrue(request["enhanced"])
        self.assertIn("upscaled, blurry", request["prompt"])
        self.assertEqual((request["strength"], request["noise"]), (0.5, 0.0))

    async def test_the_switch_is_off_by_default(self):
        await self.start(enhance=False)
        identity = self.gallery_picture(base_picture())
        answer = json.loads(
            await self.generate(prompt="a white cat", image=identity, enhance=3)
        )
        self.assertEqual(answer["状态"], "参数不对")
        self.assertIn("增强放大默认没开", answer["说明"])
        self.assertEqual(self.made_jobs(), [])
