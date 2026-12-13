"""NAI真实出图的点名门禁；只用隔离上下文，不访问图片接口或聊天平台。"""

import json
import tempfile
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import test_kira_invocation as delegation
import test_studio as fixtures
from core.agent.tool import ToolSet
from core.chat.message_elements import Reply, Text
from core.provider import LLMRequest
from core.tag import TagSet
from kira_plugin_nai_studio.core.invocation import InvocationContext
from kira_plugin_nai_studio.core.kira_compat import DelegatedNaiTool, DelegationLease
from kira_plugin_nai_studio.main import NaiStudio

IMAGE_ACTIONS = (
    "generate", "edit", "inpaint", "outpaint", "reroll", "sample", "upscale", "augment",
    "ai_upscale",
)


class ImageGateTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        config["access"]["extra_image_tools"] = True
        config["ai_upscale"]["enabled"] = True
        config["queue"].update({"capacity": 16, "per_user": 16, "cooldown": 0})
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.plugin.worker.submit = lambda jobs: tuple(
            row["id"] for row in self.plugin.repo.enqueue(jobs)
        )
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("不应请求图片接口"))

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def batch(self, text="画一只猫给我看看呗", user="alice", sid="qq:gm:gate"):
        event = fixtures.event(user=user, session=sid, images=True, text=text)
        self.ctx.sessions[event.sid] = event.session
        return event

    @staticmethod
    def decoded(value):
        return json.loads(value) if isinstance(value, str) else value

    def payload(self, tool, action):
        part = tool.parts[action]
        values = {
            "prompt": "a cat", "model": "nai4", "preset": "test-preset", "effect": "colorize",
            "image": "nai-test-image", "image_index": 1, "index": 1, "factor": 2,
        }
        self.assertFalse(set(part.required) - set(values))
        payload = {name: values[name] for name in part.required}
        if "prompt" in part.properties:
            payload["prompt"] = "a cat"
        return payload

    def assert_no_effect(self):
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    def assert_blocked(self, result):
        result = self.decoded(result)
        self.assertEqual(result["状态"], "参数不对", result)
        self.assertIn("没有点名", result["说明"])
        self.assertIn("没有提交或出图", result["说明"])
        self.assertIn("其他绘图工具", result["说明"])
        return result

    async def test_every_new_image_action_requires_name_or_owned_reply(self):
        for action in IMAGE_ACTIONS:
            with self.subTest(action=action):
                event = self.batch()
                tool = self.plugin.tools(event)[0]
                callback = AsyncMock(return_value={"状态": "已提交", "张数": 1})
                with patch.object(self.plugin, "nai_" + action, callback):
                    self.assert_blocked(await tool.execute(
                        event, action=action, params=self.payload(tool, action)
                    ))
                callback.assert_not_awaited()
        self.assert_no_effect()

    async def test_explicit_name_keeps_every_image_action_dispatchable(self):
        for action in IMAGE_ACTIONS:
            with self.subTest(action=action):
                event = self.batch("用 NAI 画猫或处理这张图")
                tool = self.plugin.tools(event)[0]
                callback = AsyncMock(return_value={"状态": "已提交", "张数": 1})
                with patch.object(self.plugin, "nai_" + action, callback):
                    result = self.decoded(await tool.execute(
                        event, action=action, params=self.payload(tool, action)
                    ))
                self.assertEqual(result["状态"], "已提交", result)
                callback.assert_awaited_once()
        self.assert_no_effect()

    async def test_name_spellings_still_allow_the_real_submit_path(self):
        for text in ("用 nai 画猫", "用 NovelAI 画猫", "用 nai5 画猫"):
            with self.subTest(text=text):
                event = self.batch(text)
                result = self.decoded(await self.plugin.tools(event)[0].execute(
                    event, action="generate", params={"prompt": "a cat"}
                ))
                self.assertEqual(result["状态"], "已提交", result)
        self.assertEqual(len(self.plugin.repo.jobs()), 3)
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_unmentioned_generate_cannot_reach_the_real_submit_path(self):
        event = self.batch()
        self.assert_blocked(await self.plugin.tools(event)[0].execute(
            event, action="generate", params={"prompt": "a cat"}
        ))
        self.assert_no_effect()

    async def test_prepare_loads_fields_but_never_grants_generation(self):
        event = self.batch()
        tool = self.plugin.tools(event)[0]
        before = deepcopy(self.plugin.repo.state(self.plugin.owner(event)))
        prepared = self.decoded(await tool.execute(
            event, action="prepare", operation="generate", features=["sampling"]
        ))
        self.assertEqual(prepared["状态"], "已准备")
        self.assertEqual(self.plugin.repo.state(self.plugin.owner(event)), before)
        self.assert_blocked(await tool.execute(
            event, action="generate", params={"prompt": "a cat", "steps": 28}
        ))
        self.assert_no_effect()

    async def test_model_parameter_is_not_an_explicit_user_name(self):
        event = self.batch()
        self.assert_blocked(await self.plugin.tools(event)[0].execute(
            event, action="generate", params={"prompt": "a cat", "model": "nai4"}
        ))
        self.assert_no_effect()

    async def test_tool_scope_text_cannot_forge_an_explicit_user_name(self):
        event = self.batch()
        tool = self.plugin.tools(event, scope_text="用 NAI 画猫")[0]
        self.assert_blocked(await tool.execute(event, action="generate", prompt="a cat"))
        self.assert_no_effect()

    async def test_attachment_and_an_old_named_message_do_not_authorize_this_turn(self):
        event = self.batch()
        old = fixtures.event(text="用 NAI 画猫").messages[-1]
        event.messages.insert(0, old)
        self.assertEqual(self.plugin.route(event)[0], "silent")
        self.assert_blocked(await self.plugin.tools(event)[0].execute(
            event, action="generate", prompt="a cat"
        ))
        self.assert_no_effect()

    async def test_reply_to_confirmed_plugin_image_keeps_the_real_submit_path(self):
        event = self.batch("改成侧脸")
        self.plugin.repo.remember_sent(event.sid, "nai-confirmed-image")
        image_chain = fixtures.event(images=True).messages[-1].chain
        event.messages[-1].chain = [
            Reply(message_id="nai-confirmed-image", chain=image_chain), Text("改成侧脸"),
        ]
        self.assertEqual(self.plugin.route(event)[0], "reply")
        result = self.decoded(await self.plugin.tools(event)[0].execute(
            event, action="generate", prompt="a cat"
        ))
        self.assertEqual(result["状态"], "已提交", result)
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_unknown_or_other_chat_reply_does_not_grant_generation(self):
        self.plugin.repo.remember_sent("qq:gm:another", "nai-other-chat")
        for identity in ("nai-unknown", "nai-other-chat"):
            with self.subTest(identity=identity):
                event = self.batch("改成侧脸")
                event.messages[-1].chain = [Reply(message_id=identity), Text("改成侧脸")]
                self.assertEqual(self.plugin.route(event)[0], "silent")
                self.assert_blocked(await self.plugin.tools(event)[0].execute(
                    event, action="generate", prompt="a cat"
                ))
        self.assert_no_effect()

    async def test_readonly_queries_still_dispatch_without_a_name(self):
        for action in ("presets", "fragments", "find", "tasks", "inspect", "status"):
            with self.subTest(action=action):
                event = self.batch("看看已有资料")
                callback = AsyncMock(return_value={"状态": "查询完成"})
                with patch.object(self.plugin, "nai_" + action, callback):
                    result = self.decoded(await self.plugin.tools(event)[0].execute(
                        event, action=action
                    ))
                self.assertEqual(result["状态"], "查询完成", result)
                callback.assert_awaited_once()
        self.assert_no_effect()

    async def test_true_previews_still_dispatch_without_a_name(self):
        for action in ("generate", "edit"):
            for preview in (True, "true", "1"):
                with self.subTest(action=action, preview=preview):
                    event = self.batch()
                    callback = AsyncMock(return_value={"状态": "预览"})
                    with patch.object(self.plugin, "nai_" + action, callback):
                        result = self.decoded(await self.plugin.tools(event)[0].execute(
                            event, action=action, params={"prompt": "a cat", "preview": preview}
                        ))
                    self.assertEqual(result["状态"], "预览", result)
                    self.assertIs(callback.await_args.kwargs["preview"], True)
        self.assert_no_effect()

    async def test_implicit_preview_only_stays_dry_without_a_name(self):
        event = self.batch("先别画，预览一下")
        callback = AsyncMock(return_value={"状态": "预览"})
        with patch.object(self.plugin, "nai_generate", callback):
            result = self.decoded(await self.plugin.tools(event)[0].execute(
                event, action="generate", prompt="a cat"
            ))
        self.assertEqual(result["状态"], "预览", result)
        self.assertIs(callback.await_args.kwargs["preview"], True)
        self.assert_no_effect()

    async def test_false_preview_is_not_a_generation_bypass(self):
        for preview in (False, "false", "0"):
            with self.subTest(preview=preview):
                event = self.batch("先别画，预览一下")
                self.assert_blocked(await self.plugin.tools(event)[0].execute(
                    event, action="generate", params={"prompt": "a cat", "preview": preview}
                ))
        self.assert_no_effect()

    async def test_flat_false_beats_nested_preview_true(self):
        event = self.batch()
        self.assert_blocked(await self.plugin.tools(event)[0].execute(
            event, action="generate", params={"prompt": "a cat", "preview": True}, preview=False
        ))
        self.assert_no_effect()

    async def test_preview_cannot_bypass_actions_without_a_preview_mode(self):
        for action in set(IMAGE_ACTIONS) - {"generate", "edit"}:
            with self.subTest(action=action):
                event = self.batch()
                callback = AsyncMock(return_value={"状态": "已提交"})
                tool = self.plugin.tools(event)[0]
                with patch.object(self.plugin, "nai_" + action, callback):
                    result = self.decoded(await tool.execute(
                        event, action=action, params={**self.payload(tool, action), "preview": True}
                    ))
                self.assertEqual(result["状态"], "参数不对", result)
                callback.assert_not_awaited()
        self.assert_no_effect()

    async def test_optout_and_completion_still_block_even_true_previews(self):
        event = self.batch("不要用 NAI 画猫")
        result = self.decoded(await self.plugin.tools(event)[0].execute(
            event, action="generate", prompt="a cat", preview=True
        ))
        self.assertIn("不调用", result["说明"])
        event = self.batch("用 NAI 画猫")
        with patch.object(self.plugin, "is_completion", return_value=True):
            result = self.decoded(await self.plugin.tools(event)[0].execute(
                event, action="generate", prompt="a cat", preview=True
            ))
        self.assertIn("不调用", result["说明"])
        self.assert_no_effect()

    async def test_a_typed_but_unsigned_delegation_marker_is_not_trusted(self):
        event = self.batch()
        context = self.plugin.invocations.capture(event).context
        event.nai_invocation = InvocationContext(
            context.caller, context.delivery, context.request_id, "delegated", "fake-child"
        )
        self.assertEqual(self.plugin.invocations.capture(event).context.source, "direct")
        self.assert_blocked(await self.plugin.tools(event)[0].execute(
            event, action="generate", prompt="a cat"
        ))
        self.assert_no_effect()

    async def test_model_supplied_invocation_cannot_grant_generation(self):
        for fields in ({"invocation": {"source": "delegated"}}, {"agent_id": "fake-child"}):
            with self.subTest(fields=fields):
                event = self.batch()
                result = self.decoded(await self.plugin.tools(event)[0].execute(
                    event, action="generate", params={"prompt": "a cat", **fields}
                ))
                self.assertEqual(result["状态"], "参数不对", result)
        self.assert_no_effect()

    async def test_signed_first_turn_delegation_without_a_name_still_submits(self):
        source = self.batch()
        origin = await self.plugin.invocations.stored_origin(self.plugin.invocations.capture(source))
        tool = DelegatedNaiTool(
            self.plugin.tools(source)[0], DelegationLease(self.plugin.invocations, origin, delegation.TASK)
        )
        child = delegation.child_event(source)
        result = self.decoded(await tool.execute(child, action="generate", prompt="a cat"))
        self.assertEqual(result["状态"], "已提交", result)
        jobs = self.plugin.repo.jobs()
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["sid"], source.sid)
        self.assertEqual(jobs[0]["owner"], self.plugin.owner(source))
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_delegation_continuation_cannot_bypass_the_gate(self):
        source = self.batch()
        origin = await self.plugin.invocations.stored_origin(self.plugin.invocations.capture(source))
        tool = DelegatedNaiTool(
            self.plugin.tools(source)[0], DelegationLease(self.plugin.invocations, origin, delegation.TASK)
        )
        child = delegation.child_event(source)
        child.agent_session.data["subagent"]["turn"] = 2
        result = self.decoded(await tool.execute(child, action="generate", prompt="a cat"))
        self.assertEqual(result["状态"], "参数不对", result)
        self.assert_no_effect()

    async def test_a_named_old_tool_cannot_authorize_an_unmentioned_new_turn(self):
        old = self.batch("用 NAI 画猫")
        tool = self.plugin.tools(old)[0]
        fresh = self.batch()
        result = self.decoded(await tool.execute(fresh, action="generate", prompt="a cat"))
        self.assertEqual(result["状态"], "参数不对", result)
        self.assertIn("本轮", result["说明"])
        self.assert_no_effect()

    async def test_fixed_definitions_and_order_survive_every_route_and_prepare(self):
        schemas, orders = [], []
        for text in ("正常聊天", "用 NAI 画猫", "不要用 NAI", "改成侧脸"):
            event = self.batch(text)
            if text == "改成侧脸":
                self.plugin.repo.remember_sent(event.sid, "nai-fixed-reply")
                event.messages[-1].chain = [Reply(message_id="nai-fixed-reply"), Text(text)]
            request = LLMRequest(tool_set=ToolSet())
            await self.plugin.ensure_tools(event, request, TagSet())
            await self.plugin.inject(event, request, TagSet())
            tool = request.tool_set.get("nai")
            schemas.append(json.dumps(tool.get_schema(), ensure_ascii=False, sort_keys=True))
            orders.append([item.name for item in request.tool_set.tools])
            if text == "正常聊天":
                before = schemas[-1]
                await tool.execute(event, action="prepare", operation="generate", features=["sampling"])
                self.assertEqual(json.dumps(tool.get_schema(), ensure_ascii=False, sort_keys=True), before)
            self.assertFalse(any(prompt.name.startswith("nai_studio") for prompt in request.system_prompt))
        self.assertTrue(all(value == schemas[0] for value in schemas))
        self.assertTrue(all(value == orders[0] for value in orders))
        self.assert_no_effect()

    async def test_silent_hint_describes_the_real_gate_only_in_the_user_prompt(self):
        event = self.batch()
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(event, request, TagSet())
        hints = [prompt for prompt in request.user_prompt if prompt.name == "nai_studio_turn"]
        self.assertEqual(len(hints), 1)
        self.assertFalse(hints[0].persist)
        self.assertIn("不要调用 NAI 出图", hints[0].content)
        self.assertIn("prepare", hints[0].content)
        self.assertFalse(any(prompt.name.startswith("nai_studio") for prompt in request.system_prompt))
        self.assert_no_effect()
