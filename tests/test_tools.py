"""Contract tests for results, the plain task list, resend and metadata."""

import asyncio
import base64
import io
import json
import struct
import tempfile
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import test_studio as fixtures
from core.chat import Group, KiraIMMessage, KiraMessageBatchEvent, MessageChain, Session, User
from core.chat.message_elements import Image, Text
from kira_plugin_nai_studio.core import metadata, search
from kira_plugin_nai_studio.core import worker as worker_module
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError, image_size
from kira_plugin_nai_studio.core.domain import GRID_POSITIONS, augment_cost
from kira_plugin_nai_studio.core.settings import normalize
from kira_plugin_nai_studio.main import (
    NaiStudio,
    StudioTool,
    character_layout,
    character_roles,
    director_entries,
)
from PIL import Image as PILImage

NAI_COMMENT = {
    "prompt": "1girl, solo, a tree",
    "uc": "lowres, bad hands",
    "steps": 28,
    "scale": 5,
    "seed": 123456789,
    "width": 832,
    "height": 1216,
    "sampler": "k_euler",
    "noise_schedule": "karras",
    "smea": False,
    "smea_dyn": True,
    "model": "nai-diffusion-4-5-full",
}

A1111_PARAMETERS = (
    "a tree, 1girl\n"
    "Negative prompt: lowres, bad hands\n"
    "Steps: 28, Sampler: Euler a, CFG scale: 7, Seed: 42, "
    "Size: 832x1216, Model: anime-mix"
)


def png_chunk(kind, body):
    crc = zlib.crc32(kind + body) & 0xFFFFFFFF
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)


def png_with_text(key, value):
    """A real PNG with one tEXt chunk inserted before IEND."""
    buffer = io.BytesIO()
    PILImage.new("RGB", (16, 16), "#224466").save(buffer, "PNG")
    raw = buffer.getvalue()
    index = raw.rindex(b"IEND") - 4
    chunk = png_chunk(b"tEXt", key.encode("ascii") + b"\x00" + value.encode("utf-8"))
    return raw[:index] + chunk + raw[index:]


def attachment_event(data, text="看看这张图"):
    return KiraMessageBatchEvent(
        supported_elements=["text", "img"],
        timestamp=1,
        adapter=SimpleNamespace(name="qq", platform="test"),
        session=Session("qq", "gm", "group", internal_id="session-one"),
        messages=[
            KiraIMMessage(
                message_id="source",
                self_id="bot",
                chain=MessageChain(
                    [
                        Text(text),
                        Image("base64://" + base64.b64encode(data).decode("ascii")),
                    ]
                ),
                timestamp=1,
                sender=User("tester", "Test"),
                group=Group("group", "Group"),
            )
        ],
    )


class MetadataTests(unittest.TestCase):
    def test_nai_comment_is_read_into_plain_facts(self):
        png = png_with_text("Comment", json.dumps(NAI_COMMENT))
        info = metadata.read(png)
        self.assertEqual(info["source"], "nai")
        self.assertEqual(info["seed"], 123456789)
        self.assertEqual(info["steps"], 28)
        self.assertEqual((info["width"], info["height"]), (832, 1216))
        self.assertEqual(info["negative"], "lowres, bad hands")
        self.assertIs(info["smea"], False)  # 实际 False 保留，但人话摘要不重复关闭项。
        self.assertEqual(
            metadata.facts(info),
            [
                "这张是 NAI 画的，种子 123456789，28 步，832x1216",
                "采样 k_euler，噪声 karras，CFG 5",
                "模型 nai-diffusion-4-5-full",
                "开了 SMEA Dynamic",
                "负向词：lowres, bad hands",
                "画面：1girl, solo, a tree",
            ],
        )

    def test_a1111_parameters_are_read_into_plain_facts(self):
        png = png_with_text("parameters", A1111_PARAMETERS)
        info = metadata.read(png)
        self.assertEqual(info["source"], "a1111")
        self.assertEqual(info["prompt"], "a tree, 1girl")
        self.assertEqual(info["negative"], "lowres, bad hands")
        self.assertEqual(info["seed"], 42)
        self.assertEqual(info["steps"], 28)
        self.assertEqual(info["scale"], 7)
        self.assertEqual(info["sampler"], "Euler a")
        self.assertEqual(info["model"], "anime-mix")
        self.assertEqual(
            metadata.facts(info),
            [
                "这张图带着生成信息，种子 42，28 步，832x1216",
                "采样 Euler a，CFG 7",
                "模型 anime-mix",
                "负向词：lowres, bad hands",
                "画面：a tree, 1girl",
            ],
        )

    def test_image_without_metadata_says_so_once(self):
        self.assertEqual(metadata.read(fixtures.PNG), {})
        self.assertEqual(metadata.facts({}), ["这张图没有带生成信息"])

    def test_v4_captions_fill_in_when_the_flat_fields_are_empty(self):
        # Relays copy the request into v4_prompt/v4_negative_prompt and leave
        # prompt/uc empty, which used to hide the picture's own UC.
        comment = dict(NAI_COMMENT)
        comment["prompt"] = ""
        comment["uc"] = ""
        comment["v4_prompt"] = {
            "caption": {
                "base_caption": "1girl, solo",
                "char_captions": [{"char_caption": "red hair"}],
            }
        }
        comment["v4_negative_prompt"] = {
            "caption": {"base_caption": "lowres, bad hands", "char_captions": []}
        }
        comment["tag_hint_uc_preset"] = "服装022"
        png = png_with_text("Comment", json.dumps(comment))
        info = metadata.read(png)
        self.assertEqual(info["prompt"], "1girl, solo red hair")
        self.assertEqual(info["negative"], "lowres, bad hands")
        self.assertEqual(info["uc_preset"], "服装022")

    def test_a_compressed_chunk_cannot_expand_past_the_text_limit(self):
        # A small zTXt chunk can inflate to a gigabyte; the reader must refuse
        # instead of allocating what the file asks for.
        bomb = zlib.compress(b"0" * (metadata.MAX_TEXT * 4))
        self.assertEqual(metadata.inflate(bomb), "")
        self.assertEqual(metadata.inflate(zlib.compress(b"1girl")), "1girl")

    def test_reading_never_touches_the_original_bytes(self):
        png = png_with_text("Comment", json.dumps(NAI_COMMENT))
        original = bytes(png)
        metadata.read(png)
        self.assertEqual(png, original)
        self.assertEqual(metadata.read(b"not an image"), {})


class ResultTests(unittest.IsolatedAsyncioTestCase):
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

    async def generate(self, **kwargs):
        return await StudioTool(self.plugin, "nai_generate", "", {}).execute(
            fixtures.event(), prompt="a tree", **kwargs
        )

    async def resend(self, index=1, task_index=0):
        return await StudioTool(self.plugin, "nai_resend", "", {}).execute(
            fixtures.event(), index=index, task_index=task_index
        )

    async def cancel(self, **kwargs):
        return await StudioTool(self.plugin, "nai_cancel", "", {}).execute(
            fixtures.event(), **kwargs
        )

    async def status(self):
        return await StudioTool(self.plugin, "nai_status", "", {}).execute(fixtures.event())

    async def upscale(self, index=1, image="", **kwargs):
        return await StudioTool(self.plugin, "nai_upscale", "", {}).execute(
            fixtures.event(), index=index, image=image, **kwargs
        )

    async def augment(self, **kwargs):
        return await StudioTool(self.plugin, "nai_augment", "", {}).execute(
            fixtures.event(), **kwargs
        )

    async def test_cancel_without_target_is_safe_and_all_is_explicit(self):
        self.plugin.worker.cancel = AsyncMock(return_value=0)
        payload = json.loads(await self.cancel())
        self.assertEqual(payload["状态"], "参数不对")
        self.assertIn("请指定 task_id、index", payload["说明"])
        self.plugin.worker.cancel.assert_not_awaited()
        result = await self.cancel(all=True)
        self.assertIn("取消了 0 个本地任务", result)
        self.plugin.worker.cancel.assert_awaited_once_with(
            self.plugin.owner(fixtures.event()), ""
        )

    async def test_cancel_by_index_points_at_the_listed_task(self):
        await self.generate(count=2)
        payload = json.loads(await self.cancel(index=5))
        self.assertEqual(payload["状态"], "参数不对")
        self.assertIn("序号要在 1 到 2 之间", payload["说明"])

    async def test_status_reports_the_estimated_anlas(self):
        await self.generate(count=1)
        await self.finish()
        payload = json.loads(await self.status())
        self.assertGreater(payload["预估 Anlas"], 0)

    async def test_preview_returns_the_final_request_without_submitting(self):
        payload = json.loads(await self.generate(preview=True, count=2))
        self.assertEqual(payload["状态"], "预览")
        self.assertEqual(payload["模型"], "nai-diffusion-4-5-full")
        self.assertEqual(payload["尺寸"], "512x512")
        self.assertEqual(payload["种子"], -1)
        self.assertEqual(payload["张数"], 2)
        self.assertIn("a tree", payload["正向"])
        self.assertIn("artist:yun cao bing", payload["正向"])
        self.assertIn("lowres, bad hands", payload["负向"])
        self.assertGreaterEqual(payload["步数"], 1)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.assertEqual(self.plugin.worker.tasks, {})
        self.plugin.client.generate.assert_not_awaited()

    async def test_no_connection_answers_with_a_result_fact(self):
        self.plugin.client.config["connections"] = "[]"
        receipt = await self.generate()
        self.assertIn('"状态": "没画成"', receipt)
        self.assertIn("还没有可用的图片接口", receipt)
        self.assertNotIn("已提交", receipt)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.assertEqual(self.plugin.worker.tasks, {})

    async def test_preview_keeps_an_explicit_seed_and_spends_nothing(self):
        payload = json.loads(await self.generate(preview=True, seed=42))
        self.assertEqual(payload["种子"], 42)
        self.assertNotIn("预估 Anlas", payload)
        self.assertEqual(self.plugin.repo.state(self.plugin.owner(fixtures.event())).get("last_batch"), None)

    async def test_character_cells_become_centers_on_the_request(self):
        roles = [
            {"prompt": "first girl", "position": "C3"},
            {"prompt": "second girl", "position": "2"},
        ]
        payload = json.loads(await self.generate(preview=True, characters=roles))
        self.assertEqual(payload["角色位置"], "C3,B1")
        self.assertIn("first girl", payload["正向"])
        self.assertIn(" | ", payload["正向"])
        await self.generate(characters=roles)
        await self.finish()
        job = self.plugin.repo.jobs(self.plugin.owner(fixtures.event()))[0]
        centers = job["request"]["character_centers"]
        self.assertEqual(centers[0], list(GRID_POSITIONS["C3"]))
        self.assertEqual(centers[1], list(GRID_POSITIONS["B1"]))

    async def test_spoken_character_positions_land_on_the_grid(self):
        roles = [
            {"prompt": "first girl", "position": "左边"},
            {"prompt": "second girl", "position": "左上"},
            {"prompt": "third girl", "position": "上排右"},
            {"prompt": "fourth girl", "position": "top left"},
        ]
        payload = json.loads(await self.generate(preview=True, characters=roles))
        self.assertEqual(payload["角色位置"], "A2,A1,C1,A1")
        self.assertIn("first girl", payload["正向"])

    async def test_curated_model_key_reaches_the_client_as_the_curated_id(self):
        await self.generate(model="nai4c")
        await self.finish()
        sent = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(sent.model, "nai-diffusion-4-5-curated")

    async def test_character_errors_are_parameter_errors(self):
        payload = json.loads(
            await self.generate(characters=[{"prompt": "x", "position": "Z9"}])
        )
        self.assertEqual(payload["状态"], "参数不对")
        self.assertIn("角色位置", payload["说明"])
        payload = json.loads(
            await self.generate(characters=[{"prompt": f"girl {i}"} for i in range(7)])
        )
        self.assertEqual(payload, {"状态": "参数不对", "说明": "nai4 最多 6 个角色"})

    async def test_vibe_reference_reaches_the_request_and_the_client(self):
        event = attachment_event(fixtures.PNG)
        result = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event, prompt="a tree", vibe=True, vibe_strength=0.8, vibe_info=0.4
            )
        )
        self.assertEqual(result["状态"], "已提交")
        await self.finish()
        job = self.plugin.repo.jobs(self.plugin.owner(event))[0]
        self.assertTrue(job["request"]["vibe"])
        self.assertEqual(job["request"]["vibe_strength"], 0.8)
        self.assertEqual(job["request"]["vibe_info"], 0.4)
        self.assertTrue(job["vibe"])
        self.assertEqual(job["request"]["reference"], "")
        sent = self.plugin.client.generate.await_args.kwargs
        self.assertEqual(sent["vibe_image"], fixtures.PNG)

    async def test_models_without_the_feature_refuse_vibe(self):
        self.plugin.plugin_cfg["access"]["mode"] = "public"
        event = attachment_event(fixtures.PNG)
        vibe = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event, prompt="a tree", model="nai5", vibe=True
            )
        )
        self.assertEqual(vibe, {"状态": "参数不对", "说明": "当前模型不支持风格参考"})

    async def test_director_keeps_sixteen_references_and_reaches_the_client(self):
        self.assertEqual(
            len(director_entries([{"image_index": 1, "description": "x"}] * 20)), 16
        )
        event = attachment_event(fixtures.PNG)
        result = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event,
                prompt="a tree",
                director=[{"image_index": 1, "description": "the coat", "strength": 0.4}],
            )
        )
        self.assertEqual(result["状态"], "已提交")
        await self.finish()
        job = self.plugin.repo.jobs(self.plugin.owner(event))[0]
        self.assertEqual(len(job["request"]["director"]), 1)
        self.assertEqual(job["request"]["director"][0]["description"], "the coat")
        self.assertEqual(job["request"]["director"][0]["strength"], 0.4)
        sent = self.plugin.client.generate.await_args.kwargs
        self.assertEqual(sent["director_images"], (fixtures.PNG,))

    async def test_inline_preset_matches_a_name_before_a_fragment_name(self):
        document = self.plugin.repo.document()
        self.plugin.repo.save_presets(
            document["revision"],
            {
                "presets": [fixtures.preset()],
                "fragments": [fixtures.fragment(name="挂机")],
                "defaults": {"nai4": "guaji_nai4"},
            },
        )
        await self.generate(preset="挂机")
        await self.finish()
        job = self.plugin.repo.jobs(self.plugin.owner(fixtures.event()))[0]
        self.assertIn("artist:yun cao bing", job["request"]["prompt"])
        self.assertNotIn("blue eyes", job["request"]["prompt"])

    async def test_inline_preset_uses_a_fragment_when_no_artist_has_the_name(self):
        document = self.plugin.repo.document()
        self.plugin.repo.save_presets(
            document["revision"],
            {
                "presets": [fixtures.preset()],
                "fragments": [fixtures.fragment(name="青眼")],
                "defaults": {"nai4": "guaji_nai4"},
            },
        )
        await self.generate(preset="青眼")
        await self.finish()
        job = self.plugin.repo.jobs(self.plugin.owner(fixtures.event()))[0]
        self.assertIn("blue eyes", job["request"]["prompt"])

    async def test_unknown_inline_preset_is_a_parameter_error(self):
        payload = json.loads(await self.generate(preset="挂机画风"))
        self.assertEqual(payload, {"状态": "参数不对", "说明": "指定预设已不存在，请重新选择"})

    async def test_status_reports_the_queue_position(self):
        payload = json.loads(await self.status())
        self.assertEqual(payload["排队"], "前面还有 0 个")
        self.assertEqual(payload["预计秒"], 0)
        self.plugin.worker.submit = lambda jobs: [self.plugin.repo.enqueue(jobs)]
        await self.generate()
        payload = json.loads(await self.status())
        self.assertEqual(payload["排队"], "前面还有 1 个")
        self.assertEqual(payload["预计秒"], 12)

    async def test_status_counts_a_failed_job_in_the_wait_estimate(self):
        # A failed job still took wall-clock time; the wait estimate used to
        # skip it because the state was spelled "error" instead of "failed".
        self.plugin.worker.submit = lambda payloads: [
            job["id"] for job in self.plugin.repo.enqueue(payloads)
        ]
        await self.generate()
        await self.generate()  # stays queued, so there is one job ahead
        older = self.plugin.repo.jobs()[1]
        self.plugin.repo.transition(older, "failed", created=older["created"] - 120)
        payload = json.loads(await self.status())
        self.assertEqual(payload["排队"], "前面还有 1 个")
        # The estimate is built from the failed job's own run time, so it has
        # to be far above the 12 s fallback. A little slack absorbs the
        # fraction of a second between enqueueing and the transition.
        self.assertGreaterEqual(payload["预计秒"], 120)
        self.assertLess(payload["预计秒"], 125)

    async def test_inherit_only_fills_fields_left_at_defaults(self):
        png = png_with_text("Comment", json.dumps(NAI_COMMENT))
        preview = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                attachment_event(png), prompt="a tree", inherit=True, steps=10, preview=True
            )
        )
        self.assertEqual(preview["状态"], "预览")
        self.assertEqual(preview["种子"], 123456789)
        self.assertEqual(preview["步数"], 10)
        self.assertEqual(preview["采样器"], "k_euler")
        self.assertEqual(preview["尺寸"], "832x1216")

        self.plugin.client.generate = AsyncMock(
            return_value=(fixtures.PNG, "primary", None, 123456789)
        )
        event = attachment_event(png)
        result = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                event, prompt="a tree", inherit=True, steps=10
            )
        )
        self.assertEqual(result["状态"], "已提交")
        await self.finish()
        request = self.plugin.repo.jobs(self.plugin.owner(event))[0]["request"]
        self.assertEqual(request["seed"], 123456789)
        self.assertEqual(request["steps"], 10)
        self.assertEqual(request["sampler"], "k_euler")
        self.assertEqual((request["width"], request["height"]), (832, 1216))
        self.assertEqual(request["reference"], "")

    async def test_inherit_says_so_when_the_picture_has_no_parameters(self):
        payload = json.loads(
            await StudioTool(self.plugin, "nai_generate", "", {}).execute(
                attachment_event(fixtures.PNG),
                prompt="a tree",
                inherit=True,
                preview=True,
            )
        )
        self.assertEqual(payload["说明"], "参考图没留下生成参数，这次没有继承。")
        self.assertEqual(payload["种子"], -1)

    async def test_retry_notes_reach_the_stored_job(self):
        async def relayed(request, reference=None, notes=None):
            notes.append("图生图强度降到 0.6 重试过")
            return fixtures.PNG, "primary", None, request.seed

        self.plugin.client.generate = relayed
        await self.generate(count=1)
        await self.finish()
        job = self.plugin.repo.jobs(self.plugin.owner(fixtures.event()))[0]
        self.assertEqual(job["notes"], ["图生图强度降到 0.6 重试过"])


    def test_settings_expose_only_the_result_prompt(self):
        for name in ("settings_schema.json", "schema.json"):
            with self.subTest(file=name):
                document = json.loads((fixtures.ROOT / name).read_text("utf-8"))
                fields = document["access"]["fields"]
                prompts = {key for key in fields if key.endswith("_prompt")}
                self.assertEqual(prompts, {"result_prompt"})
                self.assertEqual(fields["result_prompt"]["name"], "结果提示词")
                self.assertEqual(fields["result_prompt"]["default"], "")
        normalize(fixtures.defaults())

    def test_result_facts_carry_batch_summary_and_cost_wording(self):
        done = {"state": "done"}
        cancelled = {"state": "cancelled", "request_started": False, "generated": False}
        uncertain = {"state": "uncertain", "error": "CancelledError"}
        paid = {"state": "failed", "error": "图片接口 HTTP 500，没有成功"}
        local = {"state": "failed", "error": "参考图已失效或超过 24 MB",
                 "request_started": False, "generated": False}
        self.assertEqual(
            NaiStudio.result_facts([done, paid]),
            ["第 1 张画好了", "第 2 张没成（接口出错，可能已经扣费）", "两张里成一张"],
        )
        self.assertEqual(
            NaiStudio.result_facts([done, done]),
            ["第 1 张画好了", "第 2 张画好了", "两张都好了"],
        )
        switched = {"state": "done", "provider": "conn-3", "fallback_from": "conn-2"}
        self.assertEqual(
            NaiStudio.result_facts(
                [switched], {"conn-2": "relay-a", "conn-3": "relay-b"}
            ),
            ["第 1 张画好了（从 relay-a 换到 relay-b）", "一张都好了"],
        )
        self.assertEqual(
            NaiStudio.result_facts([cancelled, local, uncertain]),
            [
                "第 1 张没成（取消了，没有扣费）",
                "第 2 张没成（插件内部出错，没有扣费）",
                "第 3 张出图结果未确认（插件内部出错，可能已经扣费）",
                "共 3 张，已确认发送 0 张",
            ],
        )
        for legacy in ({"state": "cancelled"},
                       {"state": "failed", "error": "参考图已失效或超过 24 MB"}):
            self.assertIn("可能已经扣费", NaiStudio.result_facts([legacy])[0])
        empty = {"state": "uncertain", "error": "还没有可用的图片接口"}
        self.assertEqual(
            NaiStudio.result_facts([empty]),
            ["第 1 张没成（还没有可用的图片接口，没有扣费）", "一张都没成"],
        )

    async def test_completion_notice_uses_the_result_prompt(self):
        self.plugin.client.generate = AsyncMock(
            side_effect=[
                (fixtures.PNG, "primary", None, 7),
                RemoteError("图片接口 HTTP 500，没有成功"),
            ]
        )
        await self.generate(count=2)
        await self.finish()
        notice = self.ctx.event_bus.publish.await_args.args[0]
        self.assertEqual(notice.message.extra["nai_studio_prompt_key"], "result_prompt")
        facts = notice.message.extra["nai_studio_facts"]
        self.assertEqual(facts[-1], "共 2 张，已确认发送 1 张")
        self.assertIn("出图结果未确认", facts[1])
        self.assertIn("可能已经扣费", facts[1])
        self.assertNotIn("HTTP", " ".join(facts))

    async def test_nai_tasks_is_a_plain_list_without_ids(self):
        await self.generate(count=2)
        await self.finish()
        text = await self.plugin.nai_tasks(fixtures.event())
        self.assertEqual(text.splitlines(), ["刚画好了", "上一次画好了"])
        for job in self.plugin.repo.jobs():
            self.assertNotIn(job["id"], text)
        self.assertNotIn('"', text)

    async def test_nai_tasks_counts_the_older_ones_without_ordinals(self):
        for _ in range(3):
            await self.generate()
            await self.finish()
        text = await self.plugin.nai_tasks(fixtures.event())
        self.assertEqual(
            text.splitlines(),
            ["刚画好了", "上一次画好了", "再往前 2 次画好了"],
        )
        self.assertNotIn("倒数", text)

    async def test_nai_tasks_names_a_confirmed_rejection_in_plain_words(self):
        self.plugin.client.generate = AsyncMock(
            side_effect=RemoteError("图片接口 HTTP 400，参数未受理", 400)
        )
        await self.generate()
        await self.finish()
        text = await self.plugin.nai_tasks(fixtures.event())
        self.assertEqual(text, "刚没成（接口出错）")

    async def test_resend_sends_the_saved_file_again(self):
        await self.generate()
        await self.finish()
        drawn = self.plugin.client.generate.await_count
        sent = self.ctx.send_message_chain.await_count
        result = await self.plugin.nai_resend(fixtures.event())
        self.assertEqual(result, "第 1 张又发了一次，没有重新画")
        self.assertEqual(self.plugin.client.generate.await_count, drawn)
        self.assertEqual(self.ctx.send_message_chain.await_count, sent + 1)
        chain = self.ctx.send_message_chain.await_args.args[1]
        sent_image = chain[0]
        payload = sent_image.image.removeprefix("base64://")
        # 重发读的是落盘那份：画好的图存盘时补上了官方 PNG 文本块。
        saved = self.plugin.repo.image_path(self.plugin.repo.jobs()[0]["id"]).read_bytes()
        self.assertEqual(base64.b64decode(payload), saved)
        self.assertIn("a tree", metadata.read(saved)["prompt"])

    async def test_resend_errors_are_parameter_errors(self):
        first = json.loads(await self.resend())
        self.assertEqual(first, {"状态": "参数不对", "说明": "还没有发过的批次，先画一张再说"})

        await self.generate(count=2)
        await self.finish()
        second = json.loads(await self.resend(index=3))
        self.assertEqual(second["状态"], "参数不对")
        self.assertEqual(second["说明"], "上一次提交只有 2 张，序号要在 1 到 2 之间")

        state = self.plugin.repo.state(self.plugin.owner(fixtures.event()))
        self.plugin.repo.image_path(state["last_batch"][0]).unlink()
        third = json.loads(await self.resend(index=1))
        self.assertEqual(third["状态"], "参数不对")
        self.assertEqual(third["说明"], "那张图已经被清理了，重发不了")

    async def test_resend_by_task_index_sends_the_listed_picture(self):
        await self.generate(count=2)
        await self.finish()
        sent = self.ctx.send_message_chain.await_count
        result = await self.resend(task_index=2)
        self.assertEqual(result, "任务列表第 2 条又发了一次，没有重新画")
        self.assertEqual(self.ctx.send_message_chain.await_count, sent + 1)
        self.assertEqual(
            json.loads((await self.resend(task_index=7))),
            {"状态": "参数不对", "说明": "任务列表现在只有 2 条，序号要在 1 到 2 之间"},
        )

    async def test_tasks_endpoint_reports_the_queue_without_changing_it(self):
        await self.generate(count=2)
        await self.finish()
        overview = self.plugin.queue_overview()
        self.assertEqual(overview["running"], 0)
        self.assertEqual(overview["queued"], 0)
        self.assertEqual(overview["unconfirmed"], 0)
        self.assertEqual(overview["capacity"], 10)
        self.assertEqual(len(overview["recent"]), 2)
        self.assertEqual(overview["recent"][0]["state"], "done")
        self.assertEqual(overview["recent"][0]["model"], "nai-diffusion-4-5-full")
        self.assertTrue(overview["recent"][0]["prompt"].startswith("a tree"))
        self.assertEqual(len(self.plugin.repo.jobs()), 2)

    async def test_tasks_rows_carry_the_failure_reason_and_notes(self):
        await self.generate()
        await self.finish()
        job = self.plugin.repo.jobs()[0]
        self.plugin.repo.transition(job, "failed", error="图片接口 HTTP 500，没有成功")

        row = self.plugin.queue_overview()["recent"][0]
        self.assertIn("HTTP 500", row["error"])
        self.assertEqual(row["notes"], [])

        self.plugin.repo.transition(job, "done", notes=["种子被接口改过"])
        row = self.plugin.queue_overview()["recent"][0]
        self.assertEqual(row["notes"], ["种子被接口改过"])

    async def test_batch_notice_fires_even_when_rows_went_missing(self):
        await self.generate(count=2)
        await self.finish()
        survivor = self.plugin.repo.jobs()[0]
        # Simulate a crash or cleanup that left only one row of a two-row
        # batch: the batch is over, so the follow-up must still speak once.
        self.plugin.repo.transition(survivor, "done", batch="lost-row", count=2)
        published = self.ctx.event_bus.publish.await_count

        await self.plugin.completed(survivor)

        self.assertEqual(self.ctx.event_bus.publish.await_count, published + 1)
        notice = self.ctx.event_bus.publish.await_args.args[0]
        self.assertEqual(notice.message.extra["nai_studio_facts"][-1], "一张都好了")

        # The claim still deduplicates a second pass over the same batch.
        await self.plugin.completed(survivor)
        self.assertEqual(self.ctx.event_bus.publish.await_count, published + 1)

    async def test_health_map_lists_zero_traffic_connections(self):
        self.plugin.client.config["connections"] = "[]"
        self.assertEqual(self.plugin.health_map(), {})
        config = fixtures.connection_config(
            fixtures.connection("conn-1", "https://a.example", "k1", name="主力"),
            fixtures.connection("conn-2", "https://b.example", "k2"),
        )
        self.plugin.client.config = {"connections": config["connections"]}
        self.plugin.client.health.record("conn-1", True, 734.0)
        self.plugin.client.health.record("conn-1", True, 1547.0)

        health = self.plugin.health_map()

        self.assertEqual(list(health), ["conn-1", "conn-2"])
        self.assertEqual(health["conn-1"]["name"], "主力")
        self.assertEqual(health["conn-1"]["rate"], 1.0)
        self.assertEqual(health["conn-1"]["p50_ms"], 1140.5)
        self.assertEqual(health["conn-1"]["latency"], [734.0, 1547.0])
        idle = health["conn-2"]
        self.assertEqual(idle["name"], "conn-2")
        self.assertEqual(idle["attempts"], 0)
        self.assertEqual(idle["successes"], 0)
        self.assertEqual(idle["latency"], [])
        self.assertEqual(idle["rate"], 0.0)
        self.assertEqual(idle["p50_ms"], 0.0)
        self.assertEqual(idle["last_at"], 0.0)
        self.assertEqual(idle["last_error"], "")
        # Reading health must not invent stored rows for idle connections.
        self.assertEqual(list(self.plugin.repo.provider_stats()), ["conn-1"])

    async def test_health_endpoints_keep_the_now_and_map_shape(self):
        config = fixtures.connection_config(
            fixtures.connection("conn-1", "https://a.example", "k1", name="主力")
        )
        self.plugin.client.config = {"connections": config["connections"]}
        expected = self.plugin.health_map()

        providers_payload = await self.plugin.api_providers()
        self.assertIsInstance(providers_payload["now"], float)
        self.assertEqual(providers_payload["health"], expected)

        health_payload = await self.plugin.api_providers_health()
        self.assertIsInstance(health_payload["now"], float)
        self.assertEqual(health_payload["map"], expected)

    async def test_fallback_uses_the_configured_display_name(self):
        config = fixtures.connection_config(
            fixtures.connection("conn-1", "https://a.example", "k1", name="主力"),
            fixtures.connection("conn-2", "https://b.example", "k2", name="备用"),
        )
        self.plugin.client.config = {"connections": config["connections"]}
        self.assertEqual(self.plugin.connection_label("conn-2"), "备用")
        self.assertEqual(self.plugin.connection_label("gone"), "gone")
        self.assertEqual(self.plugin.connection_label(""), "")

        await self.generate()
        await self.finish()
        job = self.plugin.repo.jobs()[0]
        self.plugin.repo.transition(
            job, "done", provider="conn-1", fallback_from="conn-2"
        )

        row = self.plugin.queue_overview()["recent"][0]
        self.assertEqual(row["provider"], "conn-1")
        self.assertEqual(row["provider_name"], "主力")
        self.assertEqual(row["fallback_from"], "conn-2")
        self.assertEqual(row["fallback_name"], "备用")

        # An id that is no longer configured is shown as itself, never blank.
        self.plugin.repo.transition(job, "done", fallback_from="gone")
        row = self.plugin.queue_overview()["recent"][0]
        self.assertEqual(row["fallback_name"], "gone")

        page = await self.plugin.api_gallery()
        self.assertEqual(page["items"][0]["provider"], "conn-1")
        self.assertEqual(page["items"][0]["provider_name"], "主力")
        self.assertEqual(page["items"][0]["fallback_from"], "gone")
        self.assertEqual(page["items"][0]["fallback_from_name"], "gone")

    async def test_unconfirmed_jobs_do_not_count_as_running(self):
        await self.generate()
        await self.finish()
        self.plugin.repo.transition(self.plugin.repo.jobs()[0], "uncertain", error="结果不明")

        overview = self.plugin.queue_overview()

        self.assertEqual(overview["running"], 0)
        self.assertEqual(overview["unconfirmed"], 1)

    async def test_sweep_closes_a_job_whose_coroutine_is_gone(self):
        await self.generate()
        await self.finish()
        self.plugin.repo.transition(self.plugin.repo.jobs()[0], "requesting")

        # transition() stamps "updated" with the current time, so the age gate
        # is lifted for this case rather than faked through the clock.
        with patch.object(worker_module, "STALE_SECONDS", -1):
            settled = self.plugin.worker.sweep()

        self.assertEqual(settled, 1)
        row = self.plugin.repo.jobs()[0]
        self.assertEqual(row["state"], "uncertain")
        self.assertIn("后台线程已经不在", row["error"])

    async def test_upscale_enlarges_the_last_picture(self):
        await self.generate()
        await self.finish()
        bigger = io.BytesIO()
        PILImage.new("RGB", (128, 192), "white").save(bigger, "PNG")
        self.plugin.client.upscale = AsyncMock(return_value=bigger.getvalue())
        sent = self.ctx.send_message_chain.await_count
        width, height = image_size(fixtures.PNG)

        result = await self.plugin.nai_upscale(fixtures.event())

        self.assertEqual(result["状态"], "成功")
        self.assertEqual(result["动作"], "upscale")
        self.assertEqual((result["宽"], result["高"]), (128, 192))
        self.assertGreaterEqual(result["字节"], len(bigger.getvalue()))
        self.assertTrue(result["已发送"])
        self.assertTrue(result["编号"])
        self.assertEqual(self.ctx.send_message_chain.await_count, sent + 1)
        original = self.plugin.repo.jobs()[-1]
        enlarged = self.plugin.repo.jobs()[0]
        self.assertEqual(enlarged["state"], "done")
        self.assertEqual(enlarged["source"], "upscale")
        self.assertEqual(enlarged["derived_from"], original["id"])
        self.assertTrue(self.plugin.repo.image_path(enlarged["id"]).is_file())
        self.assertTrue(self.plugin.repo.image_path(original["id"]).is_file())
        # 字节数是图库里那份文件的大小：落盘时会补写 PNG 元数据，比接口原图大。
        self.assertEqual(
            result["字节"], self.plugin.repo.image_path(enlarged["id"]).stat().st_size
        )
        # 图库卡片显示结果图自己的尺寸，不是来源那张的。
        page = await self.plugin.api_gallery()
        self.assertEqual((page["items"][0]["width"], page["items"][0]["height"]), (128, 192))

    async def test_upscale_can_take_a_gallery_picture(self):
        await self.generate()
        await self.finish()
        original = self.plugin.repo.jobs()[0]
        bigger = io.BytesIO()
        PILImage.new("RGB", (128, 192), "white").save(bigger, "PNG")
        self.plugin.client.upscale = AsyncMock(return_value=bigger.getvalue())

        # 图库编号优先，index 超范围也不影响。
        result = await self.plugin.nai_upscale(
            fixtures.event(), index=9, image=original["id"]
        )

        self.assertEqual(result["状态"], "成功")
        self.assertEqual((result["宽"], result["高"]), (128, 192))
        self.plugin.client.upscale.assert_awaited_once()
        enlarged = self.plugin.repo.jobs()[0]
        self.assertEqual(enlarged["source"], "upscale")
        self.assertEqual(enlarged["derived_from"], original["id"])
        self.assertEqual(enlarged["request"]["prompt"], original["request"]["prompt"])

    async def test_upscale_can_run_on_this_machine(self):
        await self.generate()
        await self.finish()
        self.plugin.client.upscale = AsyncMock(side_effect=AssertionError("本机放大不该走接口"))
        width, height = image_size(fixtures.PNG)

        result = await self.plugin.nai_upscale(fixtures.event(), local=True, factor=2)

        self.assertEqual((result["宽"], result["高"]), (width * 2, height * 2))
        self.assertTrue(result["本机"])
        self.plugin.client.upscale.assert_not_awaited()
        enlarged = self.plugin.repo.jobs()[0]
        self.assertEqual(enlarged["source"], "upscale")
        page = await self.plugin.api_gallery()
        self.assertEqual((page["items"][0]["width"], page["items"][0]["height"]), (width * 2, height * 2))

    async def test_local_upscale_only_accepts_two_or_four_times(self):
        await self.generate()
        await self.finish()

        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_upscale(fixtures.event(), local=True, factor=3)

        self.assertIn("2 倍或 4 倍", str(caught.exception))
        self.assertEqual(len(self.plugin.repo.jobs()), 1)

    async def test_upscale_errors_are_parameter_errors(self):
        first = json.loads(await self.upscale())
        self.assertEqual(
            first,
            {"状态": "参数不对", "说明": "还没有发过的批次，先画一张或给个图库编号"},
        )

        await self.generate(count=2)
        await self.finish()
        second = json.loads(await self.upscale(index=3))
        self.assertEqual(second["状态"], "参数不对")
        self.assertEqual(second["说明"], "上一次提交只有 2 张，序号要在 1 到 2 之间")

        state = self.plugin.repo.state(self.plugin.owner(fixtures.event()))
        self.plugin.repo.image_path(state["last_batch"][0]).unlink()
        third = json.loads(await self.upscale(index=1))
        self.assertEqual(third["状态"], "参数不对")
        self.assertEqual(third["说明"], "那张图已经被清理了，放大不了")

        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_upscale(fixtures.event(), local="yes")
        self.assertIn("布尔值", str(caught.exception))

    async def test_augment_emotion_uses_the_mood_and_saves_the_result(self):
        await self.generate()
        await self.finish()
        original = self.plugin.repo.jobs()[-1]
        stored = self.plugin.repo.image_path(original["id"]).read_bytes()
        width, height = image_size(stored)
        changed = io.BytesIO()
        PILImage.new("RGB", (width, height), "pink").save(changed, "PNG")
        self.plugin.client.augment = AsyncMock(return_value=[changed.getvalue()])
        sent = self.ctx.send_message_chain.await_count

        result = await self.augment(effect="emotion", mood="happy", prompt="big smile")

        self.assertEqual(result["状态"], "成功")
        self.assertEqual(result["动作"], "augment")
        self.assertEqual((result["宽"], result["高"]), (width, height))
        self.assertEqual(result["费用"], augment_cost(width, height, "emotion"))
        self.plugin.client.augment.assert_awaited_once_with(
            stored, width, height, "emotion", prompt="happy;;big smile", defry=0
        )
        self.assertEqual(self.ctx.send_message_chain.await_count, sent + 1)
        saved = self.plugin.repo.jobs()[0]
        self.assertEqual(saved["state"], "done")
        self.assertEqual(saved["source"], "augment")
        self.assertEqual(saved["count"], 1)
        self.assertEqual(saved["derived_from"], original["id"])
        kept = self.plugin.repo.image_path(saved["id"]).read_bytes()
        # 存盘时补官方 PNG 文本块，像素必须还是接口返回的那张。
        self.assertEqual(
            PILImage.open(io.BytesIO(kept)).tobytes(),
            PILImage.open(changed).tobytes(),
        )
        self.assertIn("a tree", metadata.read(kept)["prompt"])
        self.assertTrue(self.plugin.repo.image_path(original["id"]).is_file())

    async def test_augment_background_removal_saves_and_sends_three_variants(self):
        await self.generate()
        await self.finish()
        original = self.plugin.repo.jobs()[-1]
        stored = self.plugin.repo.image_path(original["id"]).read_bytes()
        width, height = image_size(stored)
        pictures = []
        for size in ((32, 32), (48, 48), (64, 64)):
            buffer = io.BytesIO()
            PILImage.new("RGB", size, "white").save(buffer, "PNG")
            pictures.append(buffer.getvalue())
        self.plugin.client.augment = AsyncMock(return_value=list(pictures))
        sent = self.ctx.send_message_chain.await_count

        result = await self.augment(effect="bg-removal")

        self.assertEqual(result["状态"], "成功")
        self.assertEqual(result["费用"], augment_cost(width, height, "bg-removal"))
        self.assertEqual(
            [(item["类型"], item["宽"], item["高"]) for item in result["产物"]],
            [("masked", 32, 32), ("generated", 48, 48), ("blend", 64, 64)],
        )
        self.plugin.client.augment.assert_awaited_once_with(
            stored, width, height, "bg-removal", prompt="", defry=0
        )
        self.assertEqual(self.ctx.send_message_chain.await_count, sent + 3)
        saved = self.plugin.repo.jobs()[:3]
        self.assertEqual([row["source"] for row in saved], ["augment"] * 3)
        self.assertTrue(all(row["derived_from"] == original["id"] for row in saved))
        # 任务列表新在前，归档顺序是抠图、背景、合成。
        for row, expected in zip(saved, reversed(pictures)):
            kept = self.plugin.repo.image_path(row["id"]).read_bytes()
            self.assertEqual(
                PILImage.open(io.BytesIO(kept)).tobytes(),
                PILImage.open(io.BytesIO(expected)).tobytes(),
            )
            self.assertIn("a tree", metadata.read(kept)["prompt"])
        # 三张各按自己的实际尺寸记，卡片不会沿用来源那张的尺寸。
        page = await self.plugin.api_gallery()
        sizes = [(item["width"], item["height"]) for item in page["items"][:3]]
        self.assertEqual(sizes, [(64, 64), (48, 48), (32, 32)])

    async def test_augment_parameter_errors_are_facts_only(self):
        self.plugin.client.augment = AsyncMock(return_value=[fixtures.PNG])

        empty = json.loads(await self.augment())
        self.assertEqual(
            empty,
            {
                "状态": "参数不对",
                "说明": "要说清用哪个图片工具：emotion 改表情、colorize 上色、bg-removal 去背景",
            },
        )

        unknown = json.loads(await self.augment(effect="inpaint"))
        self.assertEqual(unknown["说明"], "图片工具只有 emotion、colorize、bg-removal 三种，换一个")

        missing_mood = json.loads(await self.augment(effect="emotion"))
        self.assertIn("24 个英文词", missing_mood["说明"])

        wrong_mood = json.loads(await self.augment(effect="emotion", mood="furious"))
        self.assertIn("24 个英文词", wrong_mood["说明"])

        too_much = json.loads(await self.augment(effect="colorize", defry=9))
        self.assertEqual(too_much["说明"], "defry 必须在 0-5 之间")

        no_batch = json.loads(await self.augment(effect="colorize"))
        self.assertEqual(no_batch["说明"], "还没有发过的批次，先画一张或给个图库编号")

        await self.generate(count=2)
        await self.finish()
        self.plugin.client.augment = AsyncMock(return_value=[fixtures.PNG])
        too_far = json.loads(await self.augment(effect="colorize", index=3))
        self.assertEqual(too_far["说明"], "上一次提交只有 2 张，序号要在 1 到 2 之间")

        state = self.plugin.repo.state(self.plugin.owner(fixtures.event()))
        self.plugin.repo.image_path(state["last_batch"][0]).unlink()
        gone = json.loads(await self.augment(effect="colorize", index=1))
        self.assertEqual(gone["说明"], "那张图已经被清理了，做不了图片工具")
        self.assertEqual(len(self.plugin.repo.jobs()), 2)

    async def test_extra_picture_tools_stay_closed_until_the_setting_is_on(self):
        self.assertEqual(
            self.plugin.augment_actions(), ("emotion", "colorize", "bg-removal")
        )
        closed = json.loads(await self.augment(effect="lineart"))
        self.assertEqual(
            closed["说明"], "这项图片工具默认没开：先在设置里打开「额外图片工具」再用"
        )
        self.assertIsNone(self.plugin.repo.state(self.plugin.owner(fixtures.event())).get("last"))

        self.plugin.plugin_cfg["access"]["extra_image_tools"] = True
        self.assertIn("pixel-snap", self.plugin.augment_actions())
        await self.generate()
        await self.finish()
        original = self.plugin.repo.jobs()[-1]
        stored = self.plugin.repo.image_path(original["id"]).read_bytes()
        width, height = image_size(stored)
        self.plugin.client.augment = AsyncMock(return_value=[fixtures.PNG])

        result = await self.augment(effect="lineart")

        self.plugin.client.augment.assert_awaited_once_with(
            stored, width, height, "lineart", prompt="", defry=0
        )
        self.assertEqual((result["状态"], result["动作"]), ("成功", "augment"))
        saved = self.plugin.repo.jobs()[0]
        self.assertEqual(saved["source"], "augment")
        self.assertEqual(saved["derived_from"], original["id"])

    async def test_pixel_snap_runs_locally_without_calling_the_interface(self):
        self.plugin.plugin_cfg["access"]["extra_image_tools"] = True
        await self.generate()
        await self.finish()
        original = self.plugin.repo.jobs()[-1]
        stored = self.plugin.repo.image_path(original["id"]).read_bytes()
        width, height = image_size(stored)
        self.plugin.client.augment = AsyncMock(return_value=[fixtures.PNG])
        made_width, made_height = image_size(fixtures.PNG)
        with patch("kira_plugin_nai_studio.core.pixel_snap.snap", return_value=fixtures.PNG) as snap:
            result = await self.augment(effect="pixel-snap")

        snap.assert_called_once_with(stored)
        self.plugin.client.augment.assert_not_awaited()
        self.assertEqual((result["宽"], result["高"]), (made_width, made_height))
        self.assertTrue(result["本机"])
        self.assertNotIn("费用", result)
        self.assertEqual(self.plugin.repo.jobs()[0]["source"], "augment")

    async def test_a_broken_pixel_picture_is_reported_as_plain_text(self):
        from kira_plugin_nai_studio.core.pixel_snap import PixelSnapError

        self.plugin.plugin_cfg["access"]["extra_image_tools"] = True
        await self.generate()
        await self.finish()

        with patch(
            "kira_plugin_nai_studio.core.pixel_snap.snap",
            side_effect=PixelSnapError("这张图里没找出像素格子，像素对齐只适合像素画"),
        ):
            payload = json.loads(await self.augment(effect="pixel-snap"))

        self.assertEqual(payload["状态"], "参数不对")
        self.assertEqual(payload["说明"], "这张图里没找出像素格子，像素对齐只适合像素画")
        self.assertEqual(len(self.plugin.repo.jobs()), 1)

    async def test_a_gallery_number_picks_the_picture_and_ignores_the_index(self):
        await self.generate()
        await self.finish()
        original = self.plugin.repo.jobs()[-1]
        handle = search.handle(original["id"])
        stored = self.plugin.repo.image_path(original["id"]).read_bytes()
        width, height = image_size(stored)
        self.plugin.client.augment = AsyncMock(return_value=[fixtures.PNG])

        result = await self.augment(effect="colorize", image=handle, index=99)

        self.assertEqual((result["宽"], result["高"]), (width, height))
        self.assertEqual(result["费用"], augment_cost(width, height, "colorize"))
        self.plugin.client.augment.assert_awaited_once_with(
            stored, width, height, "colorize", prompt="", defry=0
        )
        self.assertEqual(self.plugin.repo.jobs()[0]["derived_from"], original["id"])

    async def test_augment_records_the_picture_it_worked_on(self):
        await self.generate()
        await self.finish()
        older = self.plugin.repo.jobs()[0]
        await StudioTool(self.plugin, "nai_generate", "", {}).execute(
            fixtures.event(), prompt="a cat"
        )
        await self.finish()
        self.plugin.client.augment = AsyncMock(return_value=[fixtures.PNG])

        await self.augment(effect="colorize", image=search.handle(older["id"]))

        page = await self.plugin.api_gallery()
        row = page["items"][0]
        # 卡片记的是被改那张图自己的参数，不是上一次生成的。
        self.assertEqual(row["id"], self.plugin.repo.jobs()[0]["id"])
        # 预设会追加画风，所以只比开头，确认不是后一次的 "a cat"。
        self.assertTrue(row["prompt"].startswith("a tree"), row["prompt"])
        self.assertNotIn("a cat", row["prompt"])
        self.assertEqual(row["steps"], older["request"]["steps"])

    async def test_an_unknown_gallery_number_is_a_parameter_error(self):
        missing = json.loads(await self.augment(effect="colorize", image="nai-missing"))
        self.assertEqual(missing["说明"], "这个图库编号没有对应的图片，先查一遍再选")

    async def test_seed_and_img2img_errors_are_facts_only(self):
        self.plugin.plugin_cfg["access"]["result_prompt"] = "别贴报错，用自己的人设说"
        for seed in (4294967296, -1, 1.5, True):
            with self.subTest(seed=seed):
                result = await self.generate(seed=seed)
                self.assertEqual(
                    json.loads(result),
                    {"状态": "参数不对", "说明": "种子要在 0 到 4294967295 之间"},
                )
        result = await StudioTool(self.plugin, "nai_edit", "", {}).execute(
            fixtures.event(), prompt="a tree"
        )
        self.assertEqual(json.loads(result)["状态"], "参数不对")
        self.assertFalse(self.plugin.repo.jobs())

    async def test_inspect_reads_the_attached_bytes(self):
        png = png_with_text("Comment", json.dumps(NAI_COMMENT))
        text = await self.plugin.nai_inspect(attachment_event(png))
        self.assertEqual(
            text.splitlines()[0], "这张是 NAI 画的，种子 123456789，28 步，832x1216"
        )
        self.assertIn("画面：1girl, solo, a tree", text)

    async def test_inspect_says_so_when_nothing_is_embedded(self):
        text = await self.plugin.nai_inspect(fixtures.event(images=True))
        self.assertEqual(text, "这张图没有带生成信息")

    async def test_inspect_without_an_image_is_a_parameter_error(self):
        result = await StudioTool(self.plugin, "nai_inspect", "", {}).execute(fixtures.event())
        self.assertEqual(json.loads(result)["状态"], "参数不对")
        self.assertIn("请附图或引用图片", result)

    async def test_resend_and_inspect_are_always_visible(self):
        self.plugin.plugin_cfg["access"]["mode"] = "allowlist"
        tool = self.plugin.tools(fixtures.event())[0]
        self.assertIn("resend", tool.parts)
        self.assertIn("inspect", tool.parts)
        self.assertNotIn("generate", tool.parts)

    async def test_preset_negative_is_marked_for_multi_character_cleanup(self):
        await self.generate()
        job = self.plugin.repo.jobs()[0]
        self.assertTrue(job["request"]["negative_from_preset"])
        document = self.plugin.repo.presets()
        self.plugin.repo.save_presets(
            document["revision"],
            {
                "presets": [{**fixtures.preset(identity="plain"), "negative_prompt": None}],
                "defaults": {"nai4": "plain"},
            },
        )
        await self.generate()
        job = self.plugin.repo.jobs()[0]
        self.assertFalse(job["request"]["negative_from_preset"])


class StorageTests(unittest.TestCase):
    def test_suffix_follows_the_signature(self):
        from kira_plugin_nai_studio.core import repository

        self.assertEqual(repository.image_suffix(b"\x89PNG\r\n\x1a\n" + b"x"), ".png")
        self.assertEqual(repository.image_suffix(b"\xff\xd8\xff\xe0rest"), ".jpg")
        self.assertEqual(
            repository.image_suffix(b"RIFF\x00\x00\x00\x00WEBPVP8 "), ".webp"
        )
        self.assertEqual(repository.image_suffix(b"not an image"), ".png")

    def test_written_images_keep_their_extension(self):
        from kira_plugin_nai_studio.core.repository import Repository

        with tempfile.TemporaryDirectory() as root:
            repo = Repository(root)
            path = repo.write_image("job-one", b"\xff\xd8\xff" + b"\x00" * 8)
            self.assertEqual(path.suffix, ".jpg")
            self.assertEqual(repo.image_path("job-one"), path)
            repo._remove_image("job-one")
            self.assertFalse(path.exists())
            self.assertEqual(repo.image_path("job-one").suffix, ".png")



class EchoTests(unittest.TestCase):
    def test_relay_seed_replaces_the_requested_one(self):
        client = ImageClient({"connections": []})
        data = png_with_text("Comment", json.dumps({**NAI_COMMENT, "seed": 1941751347}))
        notes = []
        sent = SimpleNamespace(model="nai-diffusion-4-5-full", seed=20261104)
        data_out, _, _, seed = client.check_echo(
            sent, (data, "relay", None, 20261104), "relay", "openai", notes
        )
        self.assertEqual(seed, 1941751347)
        self.assertEqual(data_out, data)
        self.assertEqual(notes, ["这条接口按自己的参数出图，种子和步数不是我们给的那份"])

    def test_a_zero_seed_is_not_an_answer(self):
        client = ImageClient({"connections": []})
        data = png_with_text("Comment", json.dumps({**NAI_COMMENT, "seed": 0}))
        notes = []
        sent = SimpleNamespace(model="nai-diffusion-4-5-full", seed=20261104)
        _, _, _, seed = client.check_echo(
            sent, (data, "relay", None, 20261104), "relay", "openai", notes
        )
        self.assertEqual(seed, 20261104)
        self.assertEqual(notes, [])

    def test_official_protocol_is_taken_at_face_value(self):
        client = ImageClient({"connections": []})
        data = png_with_text("Comment", json.dumps({**NAI_COMMENT, "seed": 1941751347}))
        notes = []
        sent = SimpleNamespace(model="nai-diffusion-4-5-full", seed=20261104)
        _, _, _, seed = client.check_echo(
            sent, (data, "official", None, 20261104), "official", "novelai", notes
        )
        self.assertEqual(seed, 20261104)
        self.assertEqual(notes, [])


class CharacterPositionTests(unittest.TestCase):
    def test_v5_takes_the_full_character_cap(self):
        roles = character_roles([{"prompt": f"person{index}"} for index in range(32)], "nai5")
        self.assertEqual(len(roles), 32)
        with self.assertRaisesRegex(ValueError, "nai5 最多 32 个角色"):
            character_roles([{"prompt": f"person{index}"} for index in range(33)], "nai5")

    def test_v5_free_coordinates_keep_their_exact_point(self):
        roles = character_roles([{"prompt": "a girl", "center": {"x": 0.25, "y": 0.75}}], "nai5")
        centers, labels = character_layout(roles)
        self.assertEqual(centers, ((0.25, 0.75),))
        self.assertEqual(labels, ("原位",))

    def test_v4_only_takes_grid_cells(self):
        with self.assertRaisesRegex(ValueError, "V5 才能用 center"):
            character_roles([{"prompt": "a girl", "center": {"x": 0.5, "y": 0.5}}], "nai4")

    def test_a_character_takes_a_cell_or_a_point_not_both(self):
        with self.assertRaisesRegex(ValueError, "只填一种"):
            character_roles(
                [{"prompt": "a girl", "position": "B2", "center": {"x": 0.5, "y": 0.5}}], "nai5"
            )

    def test_coordinates_must_be_two_fractions(self):
        for center in ({}, {"x": 1.2, "y": 0.5}, {"x": True, "y": 0.5}, {"x": "0.5", "y": 0.5}):
            with self.subTest(center=center):
                with self.assertRaises(ValueError):
                    character_roles([{"prompt": "a girl", "center": center}], "nai5")


if __name__ == "__main__":
    unittest.main()

