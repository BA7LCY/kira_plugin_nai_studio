"""Contract tests for nai_inspect: bounded time, honest source, whole prompt."""

import asyncio
import json
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

import test_studio as fixtures
import test_tools as tools
from kira_plugin_nai_studio import main as naistudio
from kira_plugin_nai_studio.main import NaiStudio, PictureUnavailable, StudioTool

MISSING = {"状态": "没找到", "说明": "这张图还没下载下来，稍后再试"}


class InspectTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        cfg = fixtures.defaults()
        cfg["nai4"]["size"] = "512x512"
        cfg["queue"]["batch"] = 4
        self.plugin = NaiStudio(self.ctx, cfg)
        await self.plugin.initialize()
        self.plugin.client.generate = AsyncMock(return_value=(fixtures.PNG, "primary", None, 7))
        self.plugin.repo.save_presets(
            0, {"presets": [fixtures.preset()], "defaults": {"nai4": "guaji_nai4"}}
        )

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def finish(self):
        while self.plugin.worker.tasks:
            await asyncio.gather(*list(self.plugin.worker.tasks.values()))

    async def inspect(self, data=None, **kwargs):
        event = tools.attachment_event(data if data is not None else fixtures.PNG)
        return await StudioTool(self.plugin, "nai_inspect", "", {}).execute(event, **kwargs)

    async def test_embedded_metadata_wins_and_says_so(self):
        png = tools.png_with_text("Comment", json.dumps(tools.NAI_COMMENT))
        text = await self.inspect(png)
        lines = text.splitlines()
        self.assertEqual(lines[0], "这张是 NAI 画的，种子 123456789，28 步，832x1216")
        self.assertIn("模型 nai-diffusion-4-5-full", text)
        self.assertIn("采样 k_euler，噪声 karras，CFG 5", text)
        self.assertIn("画面：1girl, solo, a tree", text)
        self.assertEqual(lines[-1], "来源：图片自带的生成信息")

    async def test_selected_metadata_excludes_other_fields(self):
        png = tools.png_with_text("Comment", json.dumps(tools.NAI_COMMENT))
        result = json.loads(await self.inspect(png, fields=["seed"]))
        self.assertEqual(result["字段"], {"seed": 123456789})
        self.assertEqual(result["缺失"], [])

    async def test_a_long_prompt_is_shown_whole(self):
        prompt = "1girl, " + "x" * 600
        negative = "lowres, " + "y" * 500
        comment = dict(tools.NAI_COMMENT, prompt=prompt, uc=negative)
        png = tools.png_with_text("Comment", json.dumps(comment))
        text = await self.inspect(png)
        prompt_line = next(line for line in text.splitlines() if line.startswith("画面："))
        self.assertEqual(prompt_line, "画面：" + prompt)
        negative_line = next(line for line in text.splitlines() if line.startswith("负向词："))
        self.assertEqual(negative_line, "负向词：" + negative)

    async def test_no_metadata_and_no_request_stays_honest(self):
        text = await self.inspect()
        self.assertEqual(text, "这张图没有带生成信息")

    async def test_empty_picture_does_not_borrow_last_request(self):
        await StudioTool(self.plugin, "nai_generate", "", {}).execute(
            fixtures.event(), prompt="a tree"
        )
        await self.finish()
        text = await self.inspect()
        self.assertEqual(text, "这张图没有带生成信息")

    async def test_a_stalled_download_is_bounded_and_explained(self):
        async def slow(image, seconds=20):
            await asyncio.sleep(5)

        started = time.monotonic()
        with patch.object(naistudio, "INSPECT_SECONDS", 0.02):
            with patch.object(self.plugin, "load_picture", new=slow):
                text = await self.inspect()
        self.assertEqual(json.loads(text), MISSING)
        self.assertLess(time.monotonic() - started, 2.0)

    async def test_an_undownloadable_picture_is_a_fact_not_an_error(self):
        async def broken(image, seconds=20):
            raise PictureUnavailable("这张图还没下载下来，稍后再试")

        with patch.object(self.plugin, "load_picture", new=broken):
            text = await self.inspect()
        self.assertEqual(json.loads(text), MISSING)

    async def test_a_bad_image_index_is_a_parameter_error(self):
        text = await self.inspect(image_index=3)
        payload = json.loads(text)
        self.assertEqual(payload["状态"], "参数不对")
        self.assertEqual(payload["说明"], "图片序号无效，从 1 开始")
