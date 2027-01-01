"""扩图工具接到主流程：画布、蒙版、贴回原图与尺寸校验。"""

import io
import tempfile
import unittest
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.core import search
from kira_plugin_nai_studio.core.client import image_size
from kira_plugin_nai_studio.main import NaiStudio
from PIL import Image as PILImage

CANVAS = 512


def canvas(size=CANVAS):
    buffer = io.BytesIO()
    PILImage.new("RGB", (size, size), "#228866").save(buffer, "PNG")
    return buffer.getvalue()


class OutpaintFlowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        config = fixtures.defaults()
        config["nai4"]["size"] = "512x512"
        self.plugin = NaiStudio(fixtures.context(self.tmp.name), config)
        await self.plugin.initialize()
        self.plugin.client.generate = AsyncMock(side_effect=self.paint)
        self.clean = canvas()

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def paint(self, request, **_):
        buffer = io.BytesIO()
        PILImage.new("RGB", (request.width, request.height), "#3366cc").save(buffer, "PNG")
        return buffer.getvalue(), "primary", None, 7

    def gallery_picture(self, data, request=None):
        job = self.plugin.repo.add_finished(
            {
                "owner": self.plugin.owner(fixtures.event()),
                "sid": fixtures.event().sid,
                "batch": "",
                "count": 1,
                "request": request or {},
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

    def made_job(self):
        return next(item for item in self.plugin.repo.jobs() if item["source"] == "outpaint")

    async def test_outpaint_grows_the_canvas_and_keeps_the_original_pixels(self):
        text = await self.plugin.nai_outpaint(
            fixtures.event(),
            image=self.gallery_picture(self.clean),
            prompt="grass and sky",
        )
        kwargs = self.plugin.client.generate.await_args.kwargs
        reference = PILImage.open(io.BytesIO(kwargs["reference"]))
        mask = PILImage.open(io.BytesIO(kwargs["mask"]))
        # 512 的每边各扩 128（边长的 25%）→ 画布 768×768，原图贴在 (128, 128)。
        self.assertEqual(reference.size, (768, 768))
        self.assertEqual(mask.size, (768, 768))
        self.assertEqual(text["状态"], "成功")
        self.assertEqual((text["宽"], text["高"]), (768, 768))

        job = self.made_job()
        data = self.plugin.repo.image_path(job["id"]).read_bytes()
        self.assertEqual(image_size(data), (768, 768))
        made = PILImage.open(io.BytesIO(data)).convert("RGB")
        base = PILImage.open(io.BytesIO(self.clean)).convert("RGB")
        # 原图区域逐点保留，扩出来的边框才是新画的颜色。
        self.assertEqual(made.getpixel((128, 128)), base.getpixel((0, 0)))
        self.assertEqual(made.getpixel((384, 384)), base.getpixel((256, 256)))
        self.assertEqual(made.getpixel((0, 0)), (0x33, 0x66, 0xCC))
        self.assertEqual(job["request"]["width"], 768)
        self.assertTrue(job["request"]["outpaint"])

    async def test_outpaint_can_grow_one_side_only(self):
        await self.plugin.nai_outpaint(
            fixtures.event(),
            image=self.gallery_picture(self.clean),
            prompt="more room on the left",
            direction="left",
            percent=25,
        )
        kwargs = self.plugin.client.generate.await_args.kwargs
        reference = PILImage.open(io.BytesIO(kwargs["reference"]))
        mask = PILImage.open(io.BytesIO(kwargs["mask"])).convert("L")
        self.assertEqual(reference.size, (640, 512))
        # 左侧 128 像素要生成（白），原图区是黑。
        self.assertEqual(mask.getpixel((0, 0)), 255)
        self.assertEqual(mask.getpixel((639, 0)), 0)

    async def test_outpaint_falls_back_to_the_original_prompt(self):
        picture = self.gallery_picture(self.clean, request={"prompt": "a quiet lake"})
        await self.plugin.nai_outpaint(fixtures.event(), image=picture, prompt="")
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(request.prompt, "a quiet lake")

    async def test_outpaint_uses_selected_image_not_session_last(self):
        event = fixtures.event()
        selected = self.gallery_picture(self.clean, request={"prompt": "selected mountain"})
        missing = self.gallery_picture(self.clean)
        self.plugin.repo.save_state(self.plugin.owner(event), {
            "last": {"prompt": "unrelated lake"},
            "last_batch": [search.normalized_handle(selected), search.normalized_handle(missing)],
        })
        await self.plugin.nai_outpaint(event, index=1)
        self.assertEqual(self.made_job()["request"]["prompt"], "selected mountain")
        for params in ({"index": 2}, {"image": missing}):
            with self.assertRaisesRegex(ValueError, "扩图要写一句"):
                await self.plugin.nai_outpaint(event, **params)
        self.plugin.client.generate.assert_awaited_once()

    async def test_outpaint_needs_a_prompt_somewhere(self):
        with self.assertRaisesRegex(ValueError, "扩图要写一句"):
            await self.plugin.nai_outpaint(
                fixtures.event(), image=self.gallery_picture(self.clean)
            )
        self.plugin.client.generate.assert_not_awaited()

    async def test_outpaint_rejects_unknown_direction_and_odd_percent(self):
        picture = self.gallery_picture(self.clean)
        with self.assertRaisesRegex(ValueError, "扩图方向"):
            await self.plugin.nai_outpaint(
                fixtures.event(), image=picture, prompt="x", direction="north"
            )
        with self.assertRaisesRegex(ValueError, "扩图百分比"):
            await self.plugin.nai_outpaint(
                fixtures.event(), image=picture, prompt="x", percent="wide"
            )
        self.plugin.client.generate.assert_not_awaited()

    async def test_outpaint_refuses_chinese_for_nai4(self):
        with self.assertRaisesRegex(ValueError, "只收英文"):
            await self.plugin.nai_outpaint(
                fixtures.event(), image=self.gallery_picture(self.clean), prompt="一片草地"
            )
        self.plugin.client.generate.assert_not_awaited()
