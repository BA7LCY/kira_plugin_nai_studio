"""原图用途、显式参数和来源防重通过真实主入口与合成存储验证。"""

import copy
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import test_studio as fixtures
from kira_plugin_nai_studio.core.picture_application import image_request_fields
from kira_plugin_nai_studio.main import NaiStudio
from PIL import Image
from PIL.PngImagePlugin import PngInfo


def picture(values=None, *, size=(512, 512), color="red"):
    output = io.BytesIO()
    info = PngInfo()
    info.add_text("Software", "NovelAI")
    if values is not None:
        info.add_text("Comment", json.dumps(values, ensure_ascii=False))
    Image.new("RGB", size, color).save(output, "PNG", pnginfo=info)
    return output.getvalue()


def structured_values():
    positive = [
        {"char_caption": "girl", "centers": [{"x": 0.2, "y": 0.5}]},
        {"char_caption": "boy", "centers": [{"x": 0.8, "y": 0.5}]},
    ]
    negative = [
        {"char_caption": "bad hands", "centers": [{"x": 0.2, "y": 0.5}]},
        {"char_caption": "bad face", "centers": [{"x": 0.8, "y": 0.5}]},
    ]
    return {
        "model": "nai-diffusion-4-5-full",
        "v4_prompt": {"caption": {"base_caption": "scene", "char_captions": positive}, "use_coords": True},
        "v4_negative_prompt": {"caption": {"base_caption": "bad", "char_captions": negative}},
    }


class StructuredSourceTests(unittest.TestCase):
    def test_explicit_empty_negative_roles_are_not_fabricated(self):
        values = structured_values()
        values["v4_negative_prompt"]["caption"]["char_captions"] = []
        with self.assertRaises(ValueError):
            image_request_fields(picture(values))

    def test_explicit_empty_negative_centers_are_not_fabricated(self):
        values = structured_values()
        values["v4_negative_prompt"]["caption"]["char_captions"][0]["centers"] = []
        with self.assertRaises(ValueError):
            image_request_fields(picture(values))

    def test_missing_negative_roles_can_use_existing_defaults(self):
        values = structured_values()
        values["v4_negative_prompt"]["caption"].pop("char_captions")
        fields = image_request_fields(picture(values))
        self.assertEqual(fields["prompt"], "scene | girl | boy")
        self.assertEqual(fields["negative_prompt"], "bad")

    def test_missing_negative_centers_do_not_claim_a_conflicting_location(self):
        values = structured_values()
        for character in values["v4_negative_prompt"]["caption"]["char_captions"]:
            character.pop("centers")
        fields = image_request_fields(picture(values))
        self.assertEqual(fields["negative_prompt"], "bad")
        self.assertEqual(len(fields["character_centers"]), 2)

    def test_matching_explicit_negative_roles_and_centers_are_preserved(self):
        fields = image_request_fields(picture(structured_values()))
        self.assertEqual(fields["prompt"], "scene | girl, negative(bad hands) | boy, negative(bad face)")
        self.assertEqual(fields["negative_prompt"], "bad")
        self.assertEqual(len(fields["character_centers"]), 2)


class GenerationEntryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice", "bob"]
        config["queue"].update({"capacity": 8, "per_user": 8, "cooldown": 0})
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.event = fixtures.event(user="alice")
        self.ctx.sessions[self.event.sid] = self.event.session
        self.owner = self.plugin.owner(self.event)
        self.plugin.client.connections = Mock(return_value=[object()])
        self.plugin.client.any_cost_limit = Mock(return_value=False)
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("测试禁止付费调用"))
        self.plugin.worker.submit = Mock(
            side_effect=lambda jobs, **_: [job["id"] for job in self.plugin.repo.enqueue(jobs)]
        )

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def prepare(self, data, **options):
        with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(return_value=[object()])), \
                patch.object(self.plugin, "reference_bytes", new=AsyncMock(return_value=data)):
            return await self.plugin.nai_generate(self.event, prompt="a scene", model="nai5", **options)

    def jobs(self):
        return self.plugin.repo.jobs(self.owner)

    @staticmethod
    def packaged_picture():
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("image.png", picture())
        return stream.getvalue()

    async def test_actual_attachment_bytes_reject_an_image_inside_a_package(self):
        location = Path(self.tmp.name) / "attachment.bin"
        location.write_bytes(self.packaged_picture())
        attachment = Mock(to_path=AsyncMock(return_value=location))
        with self.assertRaises(ValueError):
            await self.plugin.reference_bytes([attachment])
        original = picture({"seed": 42})
        location.write_bytes(original)
        self.assertEqual(await self.plugin.reference_bytes([attachment]), original)
        self.assertEqual(self.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_dynamic_original_reader_rejects_packages_for_each_image_use(self):
        context, _ = await self.plugin._submission_context(self.event)
        base = {"named_data": self.packaged_picture(), "named_mode": "image", "vibe": False,
                "inherit": False, "precise": (), "edit": False, "image_index": None,
                "strength": 0.6, "noise": 0.1}
        director = self.plugin._fragment_image_source.__globals__["DirectorReference"](description="character")
        for changes in ({}, {"vibe": True, "named_mode": "vibe"}, {"inherit": True},
                        {"precise": ((1, director, ""),), "named_mode": "director"}):
            with self.subTest(changes=tuple(changes)):
                with self.assertRaises(ValueError):
                    await self.plugin._fragment_image_source(self.event, context, {**base, **changes})
        self.assertEqual(self.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_cached_original_still_requires_a_single_genuine_picture(self):
        data = self.packaged_picture()
        identity = hashlib.sha256(self.owner.encode() + data).hexdigest()
        self.plugin.repo.reference_path(identity).write_bytes(data)
        with self.assertRaises(ValueError):
            self.plugin._fragment_original(self.owner, identity)
        valid = picture({"seed": 42})
        valid_id = hashlib.sha256(self.owner.encode() + valid).hexdigest()
        self.plugin.repo.reference_path(valid_id).write_bytes(valid)
        self.assertEqual(self.plugin._fragment_original(self.owner, valid_id), valid)
        self.assertEqual(self.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_explicit_seed_zero_survives_fixed_inheritance(self):
        result = await self.prepare(picture({"seed": 42, "steps": 20, "scale": 6}), inherit=True, seed=0)
        self.assertEqual(json.loads(result)["状态"], "已提交")
        self.assertEqual(self.jobs()[0]["request"]["seed"], 0)
        self.plugin.client.generate.assert_not_awaited()

    async def test_unspecified_seed_and_parameters_are_read_before_edit_conversion(self):
        data = picture({"seed": 42, "steps": 20, "scale": 6, "sampler": "k_euler"})
        await self.prepare(data, inherit=True, _edit=True)
        job = self.jobs()[0]
        self.assertEqual((job["request"]["seed"], job["request"]["steps"], job["request"]["scale"]), (42, 20, 6))
        original = self.plugin.repo.reference_path(job["source_images"]["image"])
        self.assertEqual(original.read_bytes(), data)
        self.assertNotEqual(job["source_images"]["image"], job["request"]["reference"])

    async def test_legal_inherited_dimensions_are_applied_together(self):
        await self.prepare(picture({"width": 2048, "height": 1024}, size=(2048, 1024)), inherit=True)
        request = self.jobs()[0]["request"]
        self.assertEqual((request["width"], request["height"]), (2048, 1024))

    async def test_explicit_request_fields_still_override_image_fields(self):
        await self.prepare(picture({"seed": 42, "steps": 20, "scale": 6}), inherit=True,
                           seed=0, steps=7, scale=3, size="512x512")
        request = self.jobs()[0]["request"]
        self.assertEqual((request["seed"], request["steps"], request["scale"], request["width"], request["height"]),
                         (0, 7, 3, 512, 512))

    async def test_missing_reply_rejects_a_picture_with_a_trailing_archive(self):
        data = picture({"seed": 42}) + self.packaged_picture()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            self.assertEqual(image.format, "PNG")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            self.assertEqual(archive.read("image.png"), picture())
        identity = hashlib.sha256(self.owner.encode() + data).hexdigest()
        for options in ({}, {"inherit": True}, {"vibe": True}):
            with self.subTest(options=tuple(options)):
                with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(
                    side_effect=ValueError("引用消息未保留")
                )), patch.object(self.plugin.repo, "latest_session_image", return_value=data) as latest:
                    with self.assertRaises(ValueError) as caught:
                        await self.plugin.nai_generate(self.event, prompt="a scene", model="nai4", **options)
                self.assertIn("不会拿别的图顶替", str(caught.exception))
                latest.assert_not_called()
                self.assertFalse(self.plugin.repo.reference_path(identity).exists())
        self.assertEqual(self.jobs(), [])
        self.plugin.worker.submit.assert_not_called()
        self.plugin.client.generate.assert_not_awaited()

    async def test_missing_reply_never_falls_back_even_for_an_edit(self):
        with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(side_effect=ValueError("引用消息未保留"))), \
                patch.object(self.plugin.repo, "latest_session_image", return_value=picture({"seed": 42})) as latest:
            with self.assertRaises(ValueError) as caught:
                await self.plugin.nai_generate(self.event, prompt="a scene", model="nai5", _edit=True)
        self.assertIn("不会拿别的图顶替", str(caught.exception))
        latest.assert_not_called()
        self.assertEqual(self.jobs(), [])

    async def test_missing_reply_also_stops_vibe_reference(self):
        with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(side_effect=ValueError("引用消息未保留"))), \
                patch.object(self.plugin.repo, "latest_session_image", return_value=picture()) as latest:
            with self.assertRaises(ValueError) as caught:
                await self.plugin.nai_generate(self.event, prompt="a scene", model="nai4", vibe=True)
        self.assertIn("不会拿别的图顶替", str(caught.exception))
        latest.assert_not_called()
        self.assertEqual(self.jobs(), [])

    async def test_previous_uses_the_last_picture_only_when_asked(self):
        data = picture({"seed": 42})
        with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(side_effect=ValueError("引用消息未保留"))), \
                patch.object(self.plugin.repo, "latest_session_image", return_value=data) as latest:
            result = await self.plugin.nai_generate(self.event, prompt="a scene", model="nai5", previous=True)
        self.assertEqual(json.loads(result)["状态"], "已提交")
        latest.assert_called_once_with(self.event.sid, self.owner)
        job = self.jobs()[0]
        self.assertTrue(job["request"]["reference"])
        self.assertEqual(self.plugin.repo.reference_path(job["source_images"]["image"]).read_bytes(), data)

    async def test_previous_without_history_says_so(self):
        with patch.object(self.plugin.repo, "latest_session_image", return_value=None):
            with self.assertRaises(ValueError) as caught:
                await self.plugin.nai_generate(self.event, prompt="a scene", model="nai5", previous=True)
        self.assertIn("还没有能用的上一张图", str(caught.exception))
        self.assertEqual(self.jobs(), [])

    async def test_character_details_are_appended_from_another_picture(self):
        with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(return_value=[])), \
                patch.object(self.plugin, "gallery_reference",
                             new=Mock(return_value=picture(structured_values()))):
            result = await self.plugin.nai_generate(
                self.event, prompt="a scene", model="nai5",
                characters=[{"prompt": "cat"}], characters_from="nai-abc",
            )
        self.assertEqual(json.loads(result)["状态"], "已提交")
        parts = self.jobs()[0]["request"]["prompt"].split(" | ")
        self.assertEqual(parts, ["a scene", "cat", "girl, negative(bad hands)",
                                 "boy, negative(bad face)"])
        self.assertEqual(len(self.jobs()[0]["request"]["character_centers"]), 3)

    async def test_character_details_can_replace_what_the_caller_gave(self):
        with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(return_value=[])), \
                patch.object(self.plugin, "gallery_reference",
                             new=Mock(return_value=picture(structured_values()))):
            await self.plugin.nai_generate(
                self.event, prompt="a scene", model="nai5",
                characters=[{"prompt": "cat"}], characters_from="nai-abc",
                characters_mode="replace",
            )
        request = self.jobs()[0]["request"]
        self.assertEqual(request["prompt"].split(" | "),
                         ["a scene", "girl, negative(bad hands)", "boy, negative(bad face)"])
        self.assertEqual([center for center in request["character_centers"]],
                         [[0.2, 0.5], [0.8, 0.5]])

    async def test_a_plain_picture_says_it_has_no_character_details(self):
        with patch.object(self.plugin, "gallery_reference",
                          new=Mock(return_value=picture())):
            with self.assertRaises(ValueError) as caught:
                await self.plugin.nai_generate(
                    self.event, prompt="a scene", model="nai5", characters_from="nai-abc"
                )
        self.assertIn("没有角色资料", str(caught.exception))
        self.assertEqual(self.jobs(), [])

    async def test_importing_details_never_goes_over_the_model_limit(self):
        five = [{"prompt": f"c{index}"} for index in range(5)]
        with patch.object(self.plugin, "gallery_reference",
                          new=Mock(return_value=picture(structured_values()))):
            with self.assertRaises(ValueError) as caught:
                await self.plugin.nai_generate(
                    self.event, prompt="a scene", model="nai4",
                    characters=five, characters_from="nai-abc",
                )
        self.assertIn("超过了上限", str(caught.exception))
        self.assertEqual(self.jobs(), [])

    async def test_character_details_need_to_know_how_to_use_them(self):
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_generate(
                self.event, prompt="a scene", model="nai5", characters_mode="append"
            )
        self.assertIn("需要同时指定 characters_from", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_generate(
                self.event, prompt="a scene", model="nai5",
                characters_from="nai-abc", characters_mode="merge",
            )
        self.assertIn("只有 append 追加、replace 覆盖两种", str(caught.exception))

    async def test_different_vibe_images_are_distinct_but_same_bytes_are_not(self):
        data = [picture(color="red"), picture(color="blue")]
        with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(return_value=[object()])), \
                patch.object(self.plugin, "reference_bytes", new=AsyncMock(side_effect=[data[0], data[1], data[1]])):
            results = [await self.plugin.nai_generate(self.event, prompt="a scene", model="nai4", vibe=True)
                       for _ in range(3)]
        self.assertEqual(json.loads(results[0])["状态"], "已提交")
        self.assertEqual(json.loads(results[1])["状态"], "已提交")
        self.assertIn("请勿重复", results[2])
        self.assertEqual(len(self.jobs()), 2)

    async def test_director_order_is_part_of_the_source_intent(self):
        data = [picture(color="red"), picture(color="blue")]
        async def read(images, index=None):
            return data[(index or len(images)) - 1]
        with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(return_value=[object(), object()])), \
                patch.object(self.plugin, "reference_bytes", new=AsyncMock(side_effect=read)):
            first = await self.plugin.nai_generate(self.event, prompt="a scene", model="nai4",
                                                   director=[{"image_index": 1}, {"image_index": 2}])
            second = await self.plugin.nai_generate(self.event, prompt="a scene", model="nai4",
                                                    director=[{"image_index": 2}, {"image_index": 1}])
        self.assertEqual(json.loads(first)["状态"], "已提交")
        self.assertEqual(json.loads(second)["状态"], "已提交")
        self.assertEqual(len(self.jobs()), 2)
        self.assertNotEqual(self.jobs()[0]["director"], self.jobs()[1]["director"])

    async def test_allowed_sender_change_after_image_read_never_rebinds_the_job(self):
        async def read(*_):
            self.event.messages[-1].sender = fixtures.event(user="bob").messages[-1].sender
            return picture()
        with patch("kira_plugin_nai_studio.main.candidates", new=AsyncMock(return_value=[object()])), \
                patch.object(self.plugin, "reference_bytes", new=AsyncMock(side_effect=read)):
            with self.assertRaises(ValueError):
                await self.plugin.nai_generate(self.event, prompt="a scene", model="nai5", _edit=True)
        self.plugin.worker.submit.assert_not_called()
        self.assertEqual(self.plugin.repo.count_jobs(["queued"]), 0)
        self.plugin.client.generate.assert_not_awaited()

    async def test_normal_plain_source_keeps_its_existing_behavior(self):
        await self.prepare(picture(), seed=7)
        job = self.jobs()[0]
        self.assertTrue(job["request"]["reference"])
        self.assertEqual(job["request"]["seed"], 7)
        self.plugin.client.generate.assert_not_awaited()

    async def test_changing_metadata_does_not_mutate_the_input(self):
        values = {"seed": 42, "steps": 20, "scale": 6}
        before = copy.deepcopy(values)
        await self.prepare(picture(values), inherit=True)
        self.assertEqual(values, before)
