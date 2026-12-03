"""聚焦重绘接到局部重画后：请求尺寸、回贴整图与开关。"""

import io
import re
import tempfile
import unittest
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.core import search
from kira_plugin_nai_studio.core.client import image_size
from kira_plugin_nai_studio.main import NaiStudio
from PIL import Image as PILImage
from PIL import ImageDraw

CANVAS = 512


def canvas(size=CANVAS):
    buffer = io.BytesIO()
    PILImage.new("RGB", (size, size), "#228866").save(buffer, "PNG")
    return buffer.getvalue()


def circled(payload):
    image = PILImage.open(io.BytesIO(payload)).convert("RGB")
    center = image.width // 2
    ImageDraw.Draw(image).ellipse(
        (center - 20, center - 20, center + 20, center + 20),
        outline="#ff0000",
        width=8,
    )
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class FocusInpaintTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        config = fixtures.defaults()
        config["nai4"]["size"] = "512x512"
        self.plugin = NaiStudio(fixtures.context(self.tmp.name), config)
        await self.plugin.initialize()
        self.plugin.client.generate = AsyncMock(side_effect=self.paint)
        self.plugin.repo.save_presets(
            0, {"presets": [fixtures.preset()], "defaults": {"nai4": "guaji_nai4"}}
        )
        self.clean = canvas()
        self.marked = circled(self.clean)

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def paint(self, request, **_):
        buffer = io.BytesIO()
        PILImage.new("RGB", (request.width, request.height), "#3366cc").save(buffer, "PNG")
        return buffer.getvalue(), "primary", None, 7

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

    def repaint_job(self):
        return next(item for item in self.plugin.repo.jobs() if item["source"] == "inpaint")

    async def repaint(self, **kwargs):
        return await self.plugin.nai_inpaint(
            fixtures.event(),
            "turn the circle into a dog",
            image=self.gallery_picture(self.clean),
            marked=self.gallery_picture(self.marked),
            **kwargs,
        )

    async def test_focus_crops_around_the_mark_and_pastes_back(self):
        text = await self.repaint()
        kwargs = self.plugin.client.generate.await_args.kwargs
        reference = PILImage.open(io.BytesIO(kwargs["reference"]))
        mask = PILImage.open(io.BytesIO(kwargs["mask"]))
        # 圈只有几十像素大，留 96 像素边后裁出一块，再放大到约 1MP。
        self.assertEqual(reference.size[0], reference.size[1])
        self.assertGreater(reference.width, CANVAS)
        self.assertLessEqual(reference.width * reference.height, 1024 * 1024)
        self.assertEqual(mask.size, reference.size)
        self.assertEqual((text["宽"], text["高"]), (CANVAS, CANVAS))

        job = self.repaint_job()
        data = self.plugin.repo.image_path(job["id"]).read_bytes()
        self.assertEqual(image_size(data), (CANVAS, CANVAS))
        # 生成用的是放大的局部画布，图库里要记贴回后的成品尺寸。
        self.assertEqual(
            (job["request"]["width"], job["request"]["height"]), (CANVAS, CANVAS)
        )
        base = PILImage.open(io.BytesIO(self.clean)).convert("RGB")
        made = PILImage.open(io.BytesIO(data)).convert("RGB")
        for point in ((0, 0), (CANVAS - 1, 0), (0, CANVAS - 1), (CANVAS - 1, CANVAS - 1)):
            self.assertEqual(made.getpixel(point), base.getpixel(point))
        ring = (CANVAS // 2 - 20, CANVAS // 2)
        self.assertNotEqual(made.getpixel(ring), base.getpixel(ring))

    async def test_inpaint_uses_the_official_strength_and_noise(self):
        await self.repaint()
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(request.strength, 1.0)
        self.assertEqual(request.noise, 0.0)

    async def test_padding_setting_changes_how_much_is_kept_around_the_mark(self):
        crops = {}
        for padding in (32, 192):
            self.plugin.plugin_cfg["access"]["inpaint_padding"] = padding
            self.plugin.client.generate.reset_mock()
            text = await self.repaint()
            found = re.search(r"裁出 (\d+)x(\d+)", text["备注"])
            self.assertIsNotNone(found)
            crops[padding] = int(found.group(1))
        self.assertLess(crops[32], crops[192])

    async def test_focus_can_be_turned_off_with_a_fixed_size(self):
        text = await self.repaint(focus=False, size="128x128")
        self.assertEqual(text["状态"], "成功")
        kwargs = self.plugin.client.generate.await_args.kwargs
        self.assertEqual(PILImage.open(io.BytesIO(kwargs["reference"])).size, (128, 128))
        self.assertEqual(PILImage.open(io.BytesIO(kwargs["mask"])).size, (128, 128))
        # 128×128 只是生成画布，贴回原图后成品还是原图大小，回包和图库都按成品记。
        self.assertEqual((text["宽"], text["高"]), (CANVAS, CANVAS))
        job = self.repaint_job()
        self.assertEqual(
            (job["request"]["width"], job["request"]["height"]), (CANVAS, CANVAS)
        )

    async def test_focus_refuses_a_fixed_size(self):
        with self.assertRaises(ValueError) as caught:
            await self.repaint(size="128x128")
        self.assertIn("不能同时用", str(caught.exception))
        self.plugin.client.generate.assert_not_awaited()

    async def test_focus_switch_must_be_a_boolean(self):
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_inpaint(
                fixtures.event(),
                "turn the circle into a dog",
                marked=self.gallery_picture(self.marked),
                focus="yes",
            )
        self.assertIn("布尔值", str(caught.exception))

    async def test_focus_keeps_working_when_continuing_the_saved_mask(self):
        await self.repaint()
        first = self.plugin.client.generate.await_args.kwargs["reference"]
        job = self.repaint_job()
        text = await self.plugin.nai_inpaint(
            fixtures.event(), "make it blue", task=search.handle(job["id"])
        )
        second = self.plugin.client.generate.await_args.kwargs["reference"]
        self.assertEqual(text["状态"], "成功")
        self.assertEqual(
            PILImage.open(io.BytesIO(first)).size, PILImage.open(io.BytesIO(second)).size
        )
        kept = self.repaint_job()
        self.assertEqual(kept["derived_from"], job["derived_from"])
        self.assertEqual(kept["mask"], job["mask"])

    def painted_mask_pixels(self, before):
        job = next(
            item for item in self.plugin.repo.jobs() if item["source"] == "inpaint" and item["id"] not in before
        )
        saved = PILImage.open(self.plugin.repo.reference_path(job["mask"])).convert("L")
        return sum(saved.histogram()[128:]), job

    async def test_mask_grow_expands_the_area_that_gets_repainted(self):
        await self.repaint()
        plain, _job = self.painted_mask_pixels(set())
        seen = {item["id"] for item in self.plugin.repo.jobs()}
        self.plugin.plugin_cfg["access"]["mask_grow"] = 8
        await self.repaint()
        grown, _job = self.painted_mask_pixels(seen)
        self.assertGreater(grown, plain)

    async def test_mask_grow_rejects_a_bad_value(self):
        self.plugin.plugin_cfg["access"]["mask_grow"] = "big"
        with self.assertRaises(ValueError) as caught:
            await self.repaint()
        self.assertIn("蒙版扩张", str(caught.exception))
        self.plugin.client.generate.assert_not_awaited()

