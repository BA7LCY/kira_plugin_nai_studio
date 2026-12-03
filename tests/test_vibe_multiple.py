"""多张风格参考：参数解析、请求落库、预览报价与客户端传图。"""

import asyncio
import base64
import io
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import test_studio as fixtures
from core.chat import Group, KiraIMMessage, KiraMessageBatchEvent, MessageChain, Session, User
from core.chat.message_elements import Image, Text
from kira_plugin_nai_studio.core import search
from kira_plugin_nai_studio.core.domain import (
    MAX_VIBE_REFERENCES,
    ImageRequest,
    VibeReference,
)
from kira_plugin_nai_studio.main import (
    NaiStudio,
    StudioTool,
    reference_list,
    vibe_entries,
)
from PIL import Image as PILImage


def picture(color):
    buffer = io.BytesIO()
    PILImage.new("RGB", (64, 64), color).save(buffer, "PNG")
    return buffer.getvalue()


def pictures_event(payloads, text="参考这两张的画风"):
    elements = [Text(text)]
    elements.extend(
        Image("base64://" + base64.b64encode(data).decode("ascii")) for data in payloads
    )
    return KiraMessageBatchEvent(
        supported_elements=["text", "img"],
        timestamp=1,
        adapter=SimpleNamespace(name="qq", platform="test"),
        session=Session("qq", "gm", "group", internal_id="session-one"),
        messages=[
            KiraIMMessage(
                message_id="source",
                self_id="bot",
                chain=MessageChain(elements),
                timestamp=1,
                sender=User("tester", "Test"),
                group=Group("group", "Group"),
            )
        ],
    )


class VibeModelTests(unittest.TestCase):
    def test_one_boolean_still_counts_as_one_reference(self):
        request = ImageRequest("nai-diffusion-4-5-full", "a tree", vibe=True,
                                vibe_strength=0.8, vibe_info=0.4)
        self.assertEqual(request.vibe_count(), 1)
        self.assertEqual(request.effective_vibes()[0], VibeReference(0.8, 0.4))

    def test_each_reference_keeps_its_own_strength(self):
        request = ImageRequest(
            "nai-diffusion-4-5-full", "a tree", vibe=True,
            vibes=({"strength": 0.2}, VibeReference(0.9, 0.3)),
        )
        self.assertEqual(request.vibe_count(), 2)
        self.assertEqual([item.strength for item in request.effective_vibes()], [0.2, 0.9])
        self.assertEqual([item.info for item in request.effective_vibes()], [0.7, 0.3])

    def test_seventeen_references_are_refused(self):
        with self.assertRaisesRegex(ValueError, "最多 16 张"):
            ImageRequest("nai-diffusion-4-5-full", "a tree", vibe=True,
                         vibes=(VibeReference(),) * (MAX_VIBE_REFERENCES + 1))

    def test_unknown_reference_keys_are_refused(self):
        with self.assertRaisesRegex(ValueError, "只写 strength 和 info"):
            ImageRequest("nai-diffusion-4-5-full", "a tree", vibe=True,
                         vibes=({"strength": 0.5, "image": "x"},))

    def test_reference_list_accepts_single_identity_and_arrays(self):
        self.assertEqual(reference_list(""), [])
        self.assertEqual(reference_list(None), [])
        self.assertEqual(reference_list("abc"), ["abc"])
        self.assertEqual(reference_list(["a", "b"]), ["a", "b"])
        with self.assertRaisesRegex(ValueError, "编号无效"):
            reference_list(3)

    def test_vibe_entries_parse_all_three_spellings(self):
        self.assertEqual(vibe_entries(""), [])
        self.assertEqual(vibe_entries("all")[0][0], "all")
        entries = vibe_entries([2, "nai-abc", {"image_index": 1, "strength": 0.3}])
        self.assertEqual([item[0] for item in entries], [2, None, 1])
        self.assertEqual([item[2] for item in entries], ["", "nai-abc", ""])
        self.assertEqual(entries[2][1].strength, 0.3)
        self.assertEqual(entries[2][1].info, 0.7)

    def test_vibe_entries_refuse_bad_values(self):
        with self.assertRaisesRegex(ValueError, "需要数组"):
            vibe_entries("two")
        with self.assertRaisesRegex(ValueError, "最多 16 张"):
            vibe_entries([1] * (MAX_VIBE_REFERENCES + 1))
        with self.assertRaisesRegex(ValueError, "只能填 image_index"):
            vibe_entries([{"image": "nai-x", "image_index": 1}])
        with self.assertRaisesRegex(ValueError, "1 到 16"):
            vibe_entries([{"image_index": 0}])
        with self.assertRaisesRegex(ValueError, "图片序号"):
            vibe_entries([2.5])


class VibeFlowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        config = fixtures.defaults()
        config["nai4"]["size"] = "512x512"
        self.plugin = NaiStudio(fixtures.context(self.tmp.name), config)
        await self.plugin.initialize()
        self.plugin.client.generate = AsyncMock(return_value=(fixtures.PNG, "primary", None, 7))
        self.plugin.repo.save_presets(
            0, {"presets": [fixtures.preset()], "defaults": {"nai4": "guaji_nai4"}}
        )
        self.first = picture("#224466")
        self.second = picture("#aa3322")

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def finish(self):
        while self.plugin.worker.tasks:
            await asyncio.gather(*list(self.plugin.worker.tasks.values()))

    def job(self, event):
        return self.plugin.repo.jobs(self.plugin.owner(event))[0]

    async def test_all_pictures_become_separate_references(self):
        event = pictures_event([self.first, self.second])
        result = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event, prompt="a tree", vibe_refs="all"
            )
        )
        self.assertEqual(result["状态"], "已提交")
        await self.finish()
        job = self.job(event)
        self.assertEqual(len(job["request"]["vibes"]), 2)
        self.assertEqual(len(job["vibe"]), 2)
        self.assertEqual(job["request"]["reference"], "")
        sent = self.plugin.client.generate.await_args.kwargs
        self.assertEqual(sent["vibe_image"], (self.first, self.second))

    async def test_each_entry_can_set_its_own_strength(self):
        event = pictures_event([self.first, self.second])
        result = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event,
                prompt="a tree",
                vibe_refs=[{"image_index": 1, "strength": 0.9, "info": 0.5}, 2],
            )
        )
        self.assertEqual(result["状态"], "已提交")
        await self.finish()
        job = self.job(event)
        self.assertEqual(job["request"]["vibes"][0], {"strength": 0.9, "info": 0.5})
        self.assertEqual(job["request"]["vibes"][1]["strength"], 0.6)
        sent = self.plugin.client.generate.await_args.kwargs
        self.assertEqual(len(sent["vibe_image"]), 2)

    async def test_gallery_number_can_be_a_reference(self):
        event = fixtures.event(images=True)
        owner = self.plugin.owner(event)
        job = self.plugin.repo.add_finished(
            {
                "owner": owner,
                "sid": event.sid,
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
        self.plugin.repo.write_image(job["id"], self.second)
        identity = search.handle(job["id"])
        result = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event, prompt="a tree", vibe_refs=[identity]
            )
        )
        self.assertEqual(result["状态"], "已提交")
        await self.finish()
        sent = self.plugin.client.generate.await_args.kwargs
        self.assertEqual(sent["vibe_image"], self.second)

    async def test_preview_counts_every_reference(self):
        event = pictures_event([self.first, self.second])
        result = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event, prompt="a tree", vibe_refs="all", preview=True
            )
        )
        self.assertEqual(result["状态"], "预览")
        self.assertIn("2 张", result["风格参考"])
        self.assertIn("0.7", result["风格参考"])

    async def test_seventeen_entries_are_a_parameter_error(self):
        event = pictures_event([self.first])
        result = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event, prompt="a tree", vibe_refs=list(range(1, 18))
            )
        )
        self.assertEqual(result["状态"], "参数不对")
        self.assertIn("最多 16 张", result["说明"])

    async def test_one_picture_keeps_the_old_single_reference_shape(self):
        event = pictures_event([self.first])
        result = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event, prompt="a tree", vibe=True
            )
        )
        self.assertEqual(result["状态"], "已提交")
        await self.finish()
        job = self.job(event)
        self.assertEqual(len(job["vibe"]), 1)
        sent = self.plugin.client.generate.await_args.kwargs
        self.assertEqual(sent["vibe_image"], self.first)
