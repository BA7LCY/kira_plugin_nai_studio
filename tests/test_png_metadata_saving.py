"""Contract tests for the PNG text blocks written on every save.

The agent-facing files are the only place the official NovelAI comment lives,
so these tests pin both the JSON shape and the four save paths that write it.
"""

import asyncio
import io
import json
import tempfile
import unittest
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.core import png_metadata
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.main import NaiStudio, StudioTool, picture_metadata
from PIL import Image as PILImage

REQUEST = {
    "model": "nai5",
    "prompt": "一只黑猫, 1girl",
    "negative_prompt": "bad hands",
    "seed": 7,
    "steps": 23,
    "scale": 5,
    "sampler": "k_euler",
    "noise_schedule": "karras",
    "smea": False,
    "smea_dyn": True,
}


def picture(width=64, height=64, color="#224466"):
    buffer = io.BytesIO()
    PILImage.new("RGB", (width, height), color).save(buffer, "PNG")
    return buffer.getvalue()


class CommentTests(unittest.TestCase):
    def test_the_comment_follows_the_official_key_order(self):
        comment = png_metadata.build_comment(REQUEST, width=64, height=96)
        keys = list(json.loads(comment))
        self.assertEqual(
            keys,
            [
                "prompt",
                "uc",
                "seed",
                "steps",
                "width",
                "height",
                "scale",
                "sampler",
                "noise_schedule",
                "sm",
                "sm_dyn",
                "model",
            ],
        )
        self.assertEqual(json.loads(comment)["model"], "nai-diffusion-5-full")
        self.assertEqual(json.loads(comment)["sm"], False)
        self.assertEqual(json.loads(comment)["sm_dyn"], True)

    def test_chinese_prompts_stay_pure_ascii_on_disk(self):
        comment = png_metadata.build_comment(REQUEST, width=64, height=96)
        comment.encode("ascii")
        self.assertIn("\\u4e00", comment)
        self.assertNotIn("一只黑猫", comment)

    def test_a_missing_negative_and_seed_are_not_invented(self):
        comment = png_metadata.build_comment({"prompt": "a tree"}, width=64, height=64)
        values = json.loads(comment)
        self.assertEqual(values["prompt"], "a tree")
        for key in ("uc", "seed", "steps", "model"):
            self.assertNotIn(key, values)

    def test_vibe_arrays_only_appear_with_encodings(self):
        request = dict(REQUEST)
        request["vibe_encodings"] = ["enc-a", ""]
        request["vibe_strengths"] = [0.6]
        comment = json.loads(png_metadata.build_comment(request, width=64, height=64))
        self.assertEqual(comment["reference_image_multiple"], ["enc-a"])
        self.assertEqual(comment["reference_strength_multiple"], [0.6])
        self.assertEqual(
            comment["reference_information_extracted_multiple"],
            [png_metadata.VIBE_INFO],
        )

    def test_a_dataclass_request_is_accepted(self):
        request = ImageRequest(
            model="nai4",
            prompt="a tree",
            width=64,
            height=128,
            steps=18,
            seed=42,
        )
        comment = json.loads(png_metadata.build_comment(request, width=64, height=128))
        self.assertEqual(comment["model"], "nai-diffusion-4-5-full")
        self.assertEqual(comment["seed"], 42)


class SourceTests(unittest.TestCase):
    def test_short_model_keys_map_to_the_official_fingerprints(self):
        self.assertEqual(png_metadata.source_for("nai5"), "NovelAI Diffusion V5 0ADF9AB7")
        self.assertEqual(png_metadata.source_for("nai4"), "NovelAI Diffusion V4.5 4BDE2A90")
        self.assertEqual(
            png_metadata.source_for("nai-diffusion-5-curated-inpainting"),
            "NovelAI Diffusion V5 DB276663",
        )
        self.assertEqual(png_metadata.source_for("anime-mix"), "")
        self.assertEqual(png_metadata.source_for(""), "")


class AttachTests(unittest.TestCase):
    def test_attach_adds_three_text_blocks_next_to_ihdr(self):
        raw = png_metadata.attach(
            picture(),
            comment='{"prompt":"a tree"}',
            software="NovelAI",
            source="NovelAI Diffusion V4.5 4BDE2A90",
        )
        self.assertTrue(raw.startswith(png_metadata.metadata.PNG_SIGNATURE))
        self.assertGreater(len(raw), len(picture()))
        self.assertLess(raw.index(b"IHDR"), raw.index(b"Comment"))
        self.assertLess(raw.index(b"Comment"), raw.index(b"IDAT"))
        for keyword in (b"Comment", b"Software", b"Source"):
            self.assertIn(keyword, raw)

    def test_attach_replaces_old_blocks_instead_of_stacking_them(self):
        first = png_metadata.attach(picture(), comment='{"prompt":"old"}')
        second = png_metadata.attach(first, comment='{"prompt":"new"}')
        self.assertEqual(second.count(b"Comment"), 1)
        self.assertEqual(png_metadata.read_back(second)["prompt"], "new")

    def test_an_empty_value_keeps_the_existing_block(self):
        first = png_metadata.attach(picture(), comment='{"prompt":"kept"}', source="old-source")
        second = png_metadata.attach(first, software="NovelAI")
        self.assertEqual(png_metadata.read_back(second)["prompt"], "kept")
        self.assertIn(b"old-source", second)

    def test_non_png_bytes_are_returned_untouched(self):
        self.assertEqual(png_metadata.attach(b"not a png", comment="x"), b"not a png")
        jpeg = b"\xff\xd8\xff\xe0pretend"
        self.assertEqual(png_metadata.attach(jpeg, comment="x"), jpeg)

    def test_a_truncated_png_is_returned_untouched(self):
        broken = picture()[:-12]
        self.assertEqual(png_metadata.attach(broken, comment="x"), broken)

    def test_inherited_copies_the_comment_and_source_but_keeps_software(self):
        source = png_metadata.attach(
            picture(), comment='{"prompt":"from source"}', source="old-source"
        )
        derived = png_metadata.inherited(source)
        self.assertEqual(png_metadata.read_back(derived)["prompt"], "from source")
        self.assertIn(b"old-source", derived)
        self.assertEqual(derived.count(b"Software"), 1)


class PictureMetadataTests(unittest.TestCase):
    def test_the_saved_pixels_decide_width_and_height(self):
        saved = picture_metadata(picture(64, 96), REQUEST)
        info = png_metadata.read_back(saved)
        self.assertEqual((info["width"], info["height"]), (64, 96))
        self.assertEqual(info["prompt"], "一只黑猫, 1girl")
        self.assertEqual(info["negative"], "bad hands")
        self.assertEqual(info["seed"], 7)
        self.assertEqual(info["model"], "nai-diffusion-5-full")
        self.assertIn(b"NovelAI Diffusion V5 0ADF9AB7", saved)
        self.assertIn(b"Software", saved)

    def test_an_existing_official_comment_wins_over_the_request(self):
        existing = png_metadata.attach(
            picture(),
            comment='{"prompt":"relay truth","model":"nai-diffusion-4-5-full"}',
        )
        saved = picture_metadata(existing, REQUEST)
        info = png_metadata.read_back(saved)
        self.assertEqual(info["prompt"], "relay truth")
        self.assertEqual(info["model"], "nai-diffusion-4-5-full")
        self.assertIn(b"Software", saved)

    def test_dataclass_requests_work_too(self):
        request = ImageRequest(
            model="nai4", prompt="a tree", width=64, height=128, steps=18, seed=42
        )
        saved = picture_metadata(picture(), request)
        self.assertEqual(png_metadata.read_back(saved)["model"], "nai-diffusion-4-5-full")

    def test_non_png_data_is_returned_untouched(self):
        self.assertEqual(picture_metadata(b"not an image", REQUEST), b"not an image")
        jpeg = b"\xff\xd8\xff\xe0pretend"
        self.assertEqual(picture_metadata(jpeg, REQUEST), jpeg)


class SavePathTests(unittest.IsolatedAsyncioTestCase):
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
        self.owner = self.plugin.owner(fixtures.event())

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

    async def upscale(self, index=1):
        return await StudioTool(self.plugin, "nai_upscale", "", {}).execute(
            fixtures.event(), index=index
        )

    async def augment(self, **kwargs):
        return await StudioTool(self.plugin, "nai_augment", "", {}).execute(
            fixtures.event(), **kwargs
        )

    def jobs(self, source=None):
        rows = self.plugin.repo.jobs(self.owner)
        return [row for row in rows if source is None or row.get("source") == source]

    async def test_a_generated_picture_carries_the_official_comment(self):
        await self.generate(count=1)
        await self.finish()
        job = self.jobs()[0]
        path = self.plugin.repo.image_path(job["id"])
        self.assertTrue(path.is_file())
        saved = path.read_bytes()
        info = png_metadata.read_back(saved)
        self.assertIn("a tree", info["prompt"])
        self.assertEqual(info["model"], "nai-diffusion-4-5-full")
        self.assertEqual(info["seed"], 7)
        self.assertIn(b"Software\x00NovelAI", saved)
        self.assertIn(b"NovelAI Diffusion V4.5 4BDE2A90", saved)
        self.assertEqual(job["image_metadata"]["prompt"], info["prompt"])

    async def test_an_upscaled_picture_writes_the_bigger_size(self):
        await self.generate(count=1)
        await self.finish()
        big = picture(128, 128)
        self.plugin.client.upscale = AsyncMock(return_value=big)
        await self.upscale()
        job = self.jobs("upscale")[0]
        info = png_metadata.read_back(self.plugin.repo.image_path(job["id"]).read_bytes())
        self.assertEqual((info["width"], info["height"]), (128, 128))
        self.assertIn("a tree", info["prompt"])

    async def test_an_image_tool_picture_keeps_the_source_comment(self):
        await self.generate(count=1)
        await self.finish()
        self.plugin.client.augment = AsyncMock(return_value=(fixtures.PNG,))
        receipt = await self.augment(effect="colorize")
        self.assertEqual(receipt["状态"], "成功")
        job = self.jobs("augment")[0]
        info = png_metadata.read_back(self.plugin.repo.image_path(job["id"]).read_bytes())
        self.assertIn("a tree", info["prompt"])
        self.assertEqual(info["model"], "nai-diffusion-4-5-full")
