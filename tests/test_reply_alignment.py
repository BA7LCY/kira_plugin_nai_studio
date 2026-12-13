"""接单与发送回复对齐 AIIMG；只使用隔离夹具，不发真实消息或生图。"""

import asyncio
import json
import unittest
import uuid
from unittest.mock import AsyncMock, Mock

import pytest
import test_studio as fixtures
from core.agent.tool import ToolSet
from core.chat import KiraMessageBatchEvent
from core.chat.message_elements import Image, Text
from core.provider import LLMRequest
from core.tag import TagSet
from kira_plugin_nai_studio import main as main_module
from kira_plugin_nai_studio.main import NaiStudio

ACK_TEXT = (
    "已经排上队了，出图后会直接通知你；这条请求不要再提交，也不要再调用生成工具。"
    "回用户时用你自己的话说，别把字段名或这段 JSON 念出来。"
)
FULL_SENT = "结果已经由插件直接发到这个会话里了，就在这条消息旁边。"
PART_SENT = "有一部分结果已经由插件直接发到这个会话里了"


def row(state, *, generated=False, error=""):
    return {"state": state, "generated": generated, "error": error}


@pytest.mark.parametrize(
    ("group", "required", "forbidden"),
    [
        ([row("done")], [FULL_SENT], []),
        ([row("done"), row("done")], [FULL_SENT], []),
        ([row("done"), row("failed")], [PART_SENT, "1 张没有成功"], [FULL_SENT]),
        ([row("done"), row("send_uncertain", generated=True)],
         [PART_SENT, "发送结果未确认"], [FULL_SENT]),
        (
            [row("done"), row("send_uncertain", generated=True), row("failed")],
            [PART_SENT, "还有图片发送结果未确认", "1 张没有成功"],
            [FULL_SENT, "其他图片发送结果未确认"],
        ),
        (
            [
                row("done"),
                row("send_uncertain", generated=True),
                row("failed"),
                row("cancelled"),
            ],
            [PART_SENT, "还有图片发送结果未确认", "1 张没有成功"],
            [FULL_SENT, "其他图片发送结果未确认"],
        ),
        ([row("done"), row("uncertain")],
         [PART_SENT, "出图结果未确认"], [FULL_SENT]),
        ([row("failed")], ["没有发出去"], [FULL_SENT, PART_SENT]),
        ([row("failed", generated=True)], ["已生成", "未确认"], [FULL_SENT, PART_SENT]),
        ([row("send_uncertain", generated=True)], ["发送结果未确认"], [FULL_SENT, PART_SENT]),
        ([row("send_uncertain")], ["发送结果未确认"], [FULL_SENT, PART_SENT]),
        ([row("send_uncertain", generated=True), row("failed")],
         ["发送结果未确认"], [FULL_SENT, PART_SENT]),
        ([row("uncertain")], ["出图结果未确认"], [FULL_SENT, PART_SENT]),
        ([row("cancelled")], ["取消"], [FULL_SENT, PART_SENT]),
        ([row("queued")], ["未确认"], [FULL_SENT, PART_SENT]),
        ([row("ready", generated=True)], ["未确认"], [FULL_SENT, PART_SENT]),
        ([row("sending", generated=True)], ["未确认"], [FULL_SENT, PART_SENT]),
    ],
)
def test_delivery_hint_uses_only_confirmed_sends(group, required, forbidden):
    hint = NaiStudio.delivery_hint(group)
    for text in required:
        assert text in hint
    for text in forbidden:
        assert text not in hint


def test_an_empty_batch_does_not_invent_a_delivery():
    assert NaiStudio.delivery_hint([]) == ""


def test_submit_instruction_matches_the_user_and_aiimg_verbatim():
    assert getattr(main_module, "ACK_QUEUED", "") == ACK_TEXT


def test_completion_tail_prohibits_tools_media_replay_and_invented_visual_details():
    text = main_module.COMPLETION_HINT
    for fragment in ("不要再调用工具", "<file>", "图片标签", "你看不到图", "不要描述画面内容", "用你自己的话说", "JSON"):
        assert fragment in text


@pytest.mark.parametrize("state", ["send_uncertain", "failed", "cancelled", "uncertain"])
def test_generated_but_unconfirmed_is_not_reported_as_generation_failure(state):
    facts = NaiStudio.result_facts([row(state, generated=True)])
    assert "未确认" in facts[0]
    assert "没成" not in facts[0]
    assert "可能已经扣费" in facts[0]
    assert facts[-1] == "共 1 张，已确认发送 0 张"


def test_generation_uncertainty_remains_uncertain_not_failed():
    facts = NaiStudio.result_facts([row("uncertain")])
    assert "出图结果未确认" in facts[0]
    assert "没成" not in facts[0]
    assert facts[-1] == "共 1 张，已确认发送 0 张"


def test_confirmed_local_rejection_keeps_no_charge_fact():
    item = row("failed", error="参考图已失效")
    item["request_started"] = False
    assert "没有扣费" in NaiStudio.result_facts([item])[0]


class ReplyAlignmentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fixture = fixtures.PluginTests(methodName="runTest")
        await self.fixture.asyncSetUp()
        self.addAsyncCleanup(self.fixture.asyncTearDown)
        self.plugin = self.fixture.plugin
        self.ctx = self.fixture.ctx

    async def test_pending_receipt_has_exact_instruction_not_a_completion_claim(self):
        release = asyncio.Event()

        async def blocked(*args, **kwargs):
            await release.wait()
            return fixtures.PNG, "primary", None, 7

        self.plugin.client.generate = AsyncMock(side_effect=blocked)
        try:
            result = json.loads(await self.fixture.generate())
            self.assertEqual(result["状态"], "已提交")
            self.assertEqual(result["张数"], 1)
            self.assertEqual(result.get("下一步"), ACK_TEXT)
            self.ctx.send_message_chain.assert_not_awaited()
            self.assertNotEqual(self.plugin.repo.jobs()[0]["state"], "done")
        finally:
            release.set()
            await self.fixture.finish()

    async def test_registered_tool_preserves_flat_receipt_and_same_turn_guard(self):
        event = fixtures.event()
        await self.plugin.run_registered_tool("nai", event, action="prepare", operation="generate")
        result = await self.plugin.run_registered_tool(
            "nai", event, action="generate", params={"prompt": "a tree"},
        )
        self.assertEqual(result["状态"], "已提交")
        self.assertEqual(result.get("下一步"), ACK_TEXT)
        repeated = await self.plugin.run_registered_tool(
            "nai", event, action="generate", params={"prompt": "a tree"},
        )
        self.assertNotEqual(repeated["状态"], "已提交")
        await self.fixture.finish()
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        self.plugin.client.generate.assert_awaited_once()

    async def test_post_accept_warning_keeps_instruction_and_does_not_release_claim(self):
        self.plugin.remember_ack = Mock(side_effect=OSError("fixture-record-unavailable"))
        result = json.loads(await self.fixture.generate())
        self.assertEqual(result["状态"], "已提交")
        self.assertEqual(result.get("下一步"), ACK_TEXT)
        self.assertIn("请勿重复提交", result["说明"])
        await self.fixture.finish()
        self.assertEqual(len(self.plugin.repo.jobs()), 1)

    async def notice_for(self, group, template=""):
        await self.fixture.generate(count=len(group))
        await self.fixture.finish()
        jobs = self.plugin.repo.jobs()
        batch = "alignment-" + uuid.uuid4().hex
        for job, outcome in zip(jobs, group, strict=True):
            self.plugin.repo.transition(job, outcome["state"], batch=batch,
                                        generated=outcome.get("generated", False),
                                        error=outcome.get("error", ""))
        self.plugin.plugin_cfg["access"]["result_prompt"] = template
        self.ctx.event_bus.publish.reset_mock()
        sent_before = self.ctx.send_message_chain.await_count
        generated_before = self.plugin.client.generate.await_count
        await self.plugin.completed(jobs[0])
        self.ctx.event_bus.publish.assert_awaited_once()
        notice = self.ctx.event_bus.publish.await_args.args[0]
        event = KiraMessageBatchEvent(
            supported_elements=notice.supported_elements,
            timestamp=notice.timestamp,
            adapter=notice.adapter,
            session=notice.session,
            messages=[notice.message],
        )
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(event, request, TagSet())
        prompts = [item for item in request.user_prompt if item.name == "nai_studio_completion"]
        self.assertEqual(len(prompts), 1)
        self.assertFalse(prompts[0].persist)
        self.assertTrue(all(isinstance(item, Text) for item in notice.message.chain))
        self.assertFalse(any(isinstance(item, Image) for item in notice.message.chain))
        self.assertEqual(self.ctx.send_message_chain.await_count, sent_before)
        self.assertEqual(self.plugin.client.generate.await_count, generated_before)
        text = prompts[0].to_string()
        self.assertNotIn("a tree", text)
        self.assertNotIn(str(self.plugin.repo.image_path(jobs[0]["id"])), text)
        return notice, text

    async def test_success_notice_keeps_custom_template_and_facts_exactly_once(self):
        notice, text = await self.notice_for([row("done")], "按人设说：{{facts}}")
        facts = "\n".join(notice.message.extra["nai_studio_facts"])
        self.assertTrue(text.startswith("按人设说："))
        self.assertEqual(text.count(facts), 1)
        self.assertIn(FULL_SENT, text)
        self.assertIn("用你自己的话说", text)
        self.assertIn("不要描述画面内容", text)
        self.assertIn("不要再调用工具", text)

    async def test_partial_notice_does_not_claim_the_whole_batch_was_sent(self):
        _, text = await self.notice_for([row("done"), row("failed")])
        self.assertIn(PART_SENT, text)
        self.assertIn("1 张没有成功", text)
        self.assertNotIn(FULL_SENT, text)

    async def test_delivery_unknown_notice_does_not_claim_success_or_retry(self):
        notice, text = await self.notice_for([row("send_uncertain", generated=True)])
        self.assertIn("发送结果未确认", text)
        self.assertIn("可能已经送到", text)
        self.assertNotIn(FULL_SENT, text)
        self.assertNotIn("没成", "\n".join(notice.message.extra["nai_studio_facts"]))
        self.assertIn("不要再调用工具", text)

    async def test_mixed_notice_keeps_sent_unknown_and_failed_separate(self):
        notice, text = await self.notice_for(
            [row("done"), row("send_uncertain", generated=True), row("failed")]
        )
        self.assertIn(PART_SENT, text)
        self.assertIn("还有图片发送结果未确认", text)
        self.assertIn("1 张没有成功", text)
        self.assertNotIn("其他图片发送结果未确认", text)
        self.assertNotIn(FULL_SENT, text)
        self.assertEqual(
            notice.message.extra["nai_studio_facts"][-1], "共 3 张，已确认发送 1 张"
        )

    async def test_failed_generation_notice_does_not_claim_a_delivery(self):
        _, text = await self.notice_for([row("failed", error="fixture-no-output")])
        self.assertIn("没有发出去", text)
        self.assertNotIn(FULL_SENT, text)
        self.assertNotIn(PART_SENT, text)

    async def test_real_unconfirmed_send_is_described_without_a_second_generation(self):
        self.ctx.send_message_chain.return_value = None
        await self.fixture.generate()
        await self.fixture.finish()
        self.assertEqual(self.plugin.repo.jobs()[0]["state"], "send_uncertain")
        notice = self.ctx.event_bus.publish.await_args.args[0]
        self.assertIn("发送结果未确认", notice.message.extra.get("nai_studio_delivery_hint", ""))
        self.plugin.client.generate.assert_awaited_once()
        self.ctx.send_message_chain.assert_awaited_once()

    async def test_legacy_notice_with_no_delivery_evidence_makes_no_sent_claim(self):
        event = fixtures.event()
        event.messages[-1].extra = {"nai_studio_completion": True, "nai_studio_facts": ["第 1 张画好了"]}
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(event, request, TagSet())
        text = next(item.to_string() for item in request.user_prompt if item.name == "nai_studio_completion")
        self.assertNotIn(FULL_SENT, text)
        self.assertIn("用你自己的话说", text)
        self.assertIn("你看不到图", text)

    async def test_delivery_hint_does_not_change_the_cached_tool_block(self):
        normal = fixtures.event()
        first = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(normal, first, TagSet())
        await first.tool_set.get("nai").execute(normal, action="prepare", operation="generate")
        fingerprint = self.plugin.tool_block_fingerprint(first)
        notice = fixtures.event()
        notice.messages[-1].extra = {
            "nai_studio_completion": True,
            "nai_studio_facts": ["第 1 张画好了"],
            "nai_studio_delivery_hint": FULL_SENT,
        }
        second = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(notice, second, TagSet())
        self.assertEqual(self.plugin.tool_block_fingerprint(second), fingerprint)
