"""确认原聊天代次和最后异步读取后的权限；全部接口与投递均替换为合成操作。"""

import json
import tempfile
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import test_studio as fixtures
from core.chat import Session, User
from kira_plugin_nai_studio.core import focused_inpaint
from kira_plugin_nai_studio.core.client import image_size
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.kira_compat import session_peer_id
from kira_plugin_nai_studio.main import NaiStudio


class IdentityDeliveryHardeningTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        config["queue"].update({"capacity": 8, "per_user": 8, "cooldown": 0})
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.plugin.worker.submit = lambda jobs: tuple(row["id"] for row in self.plugin.repo.enqueue(jobs))
        self.plugin.client.generate = AsyncMock(return_value=(fixtures.PNG, "conn-1", None, 123))
        self.plugin.client.upscale = AsyncMock(return_value=fixtures.PNG)
        self.event = fixtures.event(user="alice", images=True, text="用 nai5 画一张人物肖像")
        self.ctx.sessions[self.event.sid] = self.event.session
        self.owner = self.plugin.owner(self.event)

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def replace_session(self):
        old = self.event.session
        self.ctx.sessions[self.event.sid] = Session(
            old.adapter_name, old.session_type, session_peer_id(old), internal_id="new-session-generation",
        )

    async def generate(self):
        return await self.plugin.run_registered_tool(
            "nai", self.event, action="generate", prompt="portrait", model="nai5",
        )

    @staticmethod
    def reply_text(result):
        # 直调回包统一成字典后，断言仍按原文查关键词，避免只改键名把语义改窄。
        return json.dumps(result, ensure_ascii=False)

    def ready_job(self):
        job = self.plugin.repo.enqueue([{
            "owner": self.owner, "sid": self.event.sid, "batch": "source-batch", "count": 1,
            "request": asdict(ImageRequest(model="nai5", prompt="portrait")),
            "target": {"internal_id": self.event.session.internal_id}, "source": "generate",
        }])[0]
        self.plugin.repo.write_image(job["id"], fixtures.PNG)
        self.plugin.repo.transition(job, "ready")
        state = self.plugin.repo.state(self.owner)
        state.update({"last_batch": [job["id"]], "last": job["request"]})
        self.plugin.repo.save_state(self.owner, state)
        return job

    def test_session_peer_id_prefers_the_new_field(self):
        class NewSession:
            peer_id = "new-peer"

            @property
            def session_id(self):
                raise AssertionError("不应读取已弃用的旧字段")

        self.assertEqual(session_peer_id(NewSession()), "new-peer")
        self.assertEqual(
            session_peer_id(SimpleNamespace(peer_id="new-peer", session_id="old-peer")),
            "new-peer",
        )

    def test_session_peer_id_falls_back_for_the_old_host(self):
        self.assertEqual(session_peer_id(SimpleNamespace(session_id="old-peer")), "old-peer")

    async def test_direct_submit_rejects_a_replaced_session_before_queueing(self):
        self.replace_session()
        result = await self.generate()
        self.assertIn("原聊天", self.reply_text(result))
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_direct_submit_keeps_a_matching_original_session(self):
        result = await self.generate()
        self.assertEqual(result["状态"], "已提交")
        job = self.plugin.repo.jobs(self.owner)[0]
        self.assertEqual(job["target"]["internal_id"], self.event.session.internal_id)
        self.assertEqual(job["target"]["sender"]["user_id"], "alice")
        self.plugin.client.generate.assert_not_awaited()

    async def test_submit_does_not_replace_the_caller_after_an_async_capability_read(self):
        self.plugin.plugin_cfg["access"]["allowlist"] = ["alice", "bob"]
        capability = self.ctx.adapter_mgr.get_adapter("qq").get_capability(None)

        async def changed_sender():
            self.event.messages[-1].sender = User("bob", "Bob")
            return SimpleNamespace(supported_elements=["text", "img"])

        capability.get_message_metadata = AsyncMock(side_effect=changed_sender)
        result = await self.generate()
        self.assertIn("变化", self.reply_text(result))
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_a_ready_image_is_not_sent_to_a_replaced_session(self):
        job = self.ready_job()
        self.replace_session()
        with self.assertRaisesRegex(ValueError, "原聊天"):
            await self.plugin.process(job)
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()
        self.assertTrue(self.plugin.repo.image_path(job["id"]).is_file())

    async def test_a_ready_image_uses_the_confirmed_original_session_object(self):
        job = self.ready_job()
        await self.plugin.process(job)
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_awaited_once()
        self.assertIs(self.ctx.send_message_chain.await_args.args[0], self.event.session)
        self.assertEqual(job["state"], "done")

    async def test_upscale_rechecks_permission_after_the_last_source_read(self):
        self.ready_job()

        async def source_read(function, *args, **kwargs):
            value = function(*args, **kwargs)
            if function is image_size:
                self.plugin.plugin_cfg["access"]["allowlist"] = []
            return value

        # 放大不使用绘图参数组，prepare 只加载动作本身。
        await self.plugin.run_registered_tool(
            "nai", self.event, action="prepare", operation="upscale",
        )
        with patch("kira_plugin_nai_studio.main.asyncio.to_thread", side_effect=source_read):
            result = await self.plugin.run_registered_tool(
                "nai", self.event, action="upscale", index=1
            )
        # 读完原图后再查权限，只能拿到说明，不能出现成功回包。
        self.assertIn("模型不在可选范围", self.reply_text(result))
        self.plugin.client.upscale.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()
        self.assertEqual(len(self.plugin.repo.jobs(self.owner)), 1)

    async def test_upscale_rejected_before_the_entry_has_no_request(self):
        self.ready_job()
        await self.plugin.run_registered_tool(
            "nai", self.event, action="prepare", operation="upscale",
        )
        self.plugin.plugin_cfg["access"]["allowlist"] = []
        await self.plugin.run_registered_tool("nai", self.event, action="upscale", index=1)
        self.plugin.client.upscale.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def inpaint(self, *, revoke=False):
        prepare = Mock(return_value=(fixtures.PNG, b"mask"))
        # 聚焦重绘同样先准备底图与蒙版；这里换成合成结果，权限复检仍落在最后一次准备之后。
        focus = focused_inpaint.Focus(
            left=0, top=0, right=64, bottom=64, width=1024, height=1024, scale=16.0, enlarged=True,
        )
        focus_prepare = Mock(return_value=(fixtures.PNG, b"mask", focus))

        async def prepared(function, *args, **kwargs):
            value = function(*args, **kwargs)
            if revoke and function in (prepare, focus_prepare):
                self.plugin.plugin_cfg["access"]["allowlist"] = []
            return value

        mark = SimpleNamespace(found=True, mask=b"mask", kind="circle")
        # 直调动作前先按 F70 的规则加载它，后面才走到真正的重画实现。
        await self.plugin.run_registered_tool(
            "nai", self.event, action="prepare", operation="inpaint",
        )
        with (
            patch("kira_plugin_nai_studio.main.candidates", AsyncMock(return_value=[object()])),
            patch("kira_plugin_nai_studio.main.reference", AsyncMock(return_value=fixtures.PNG)),
            patch("kira_plugin_nai_studio.main.marks.detect", Mock(return_value=mark)),
            patch("kira_plugin_nai_studio.main.marks.prepare", prepare),
            patch("kira_plugin_nai_studio.main.focused_inpaint.prepare", focus_prepare),
            patch(
                "kira_plugin_nai_studio.main.focused_inpaint.compose",
                Mock(return_value=fixtures.PNG),
            ),
            # 合成蒙版不是真的 PIL 图，落库那一步换成固定字节。
            patch("kira_plugin_nai_studio.main.marks.encode_mask", Mock(return_value=b"mask-png")),
            patch("kira_plugin_nai_studio.main.marks.composite", Mock(return_value=fixtures.PNG)),
            patch("kira_plugin_nai_studio.main.asyncio.to_thread", side_effect=prepared),
        ):
            return await self.plugin.run_registered_tool(
                "nai", self.event, action="inpaint", prompt="portrait", model="nai5",
            )

    async def test_inpaint_rechecks_permission_after_the_last_mask_prepare(self):
        result = await self.inpaint(revoke=True)
        # 最后一次蒙版准备之后再查权限，只能拿回说明，不会提交生成。
        self.assertIn("模型不在可选范围", self.reply_text(result))
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs(self.owner), [])

    async def test_inpaint_rejected_before_the_entry_has_no_request(self):
        self.plugin.plugin_cfg["access"]["allowlist"] = []
        await self.inpaint()
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_inpaint_matching_context_keeps_owner_target_and_actual_seed(self):
        result = await self.inpaint()
        self.assertEqual(result["状态"], "成功")
        self.plugin.client.generate.assert_awaited_once()
        self.ctx.send_message_chain.assert_awaited_once()
        self.assertIs(self.ctx.send_message_chain.await_args.args[0], self.event.session)
        job = self.plugin.repo.jobs(self.owner)[0]
        self.assertEqual(job["target"]["internal_id"], self.event.session.internal_id)
        self.assertEqual(job["request"]["seed"], 123)
