"""Single-entry tool flow; all image work is planned or stopped before submission."""

import json
import tempfile
import unittest
from copy import deepcopy
from itertools import product
from unittest.mock import AsyncMock, patch

import test_kira_invocation as delegation
import test_studio as fixtures
from core.agent.tool import ToolSet
from core.provider import LLMRequest
from core.tag import TagSet
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.kira_compat import DelegatedNaiTool, DelegationLease
from kira_plugin_nai_studio.core.tool_catalog import tool_specs
from kira_plugin_nai_studio.core.tool_discovery import (
    ToolScope,
    prepare_result,
    project_spec,
    validate_call,
)
from kira_plugin_nai_studio.main import NaiStudio


class DiscoveryFlowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        config["access"]["extra_image_tools"] = True
        config["ai_upscale"]["enabled"] = True
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.plugin.worker.submit = lambda jobs: tuple(
            row["id"] for row in self.plugin.repo.enqueue(jobs)
        )
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("offline flow"))

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def event(self, text="画一只猫给我看看呗", sid="qq:gm:flow"):
        event = fixtures.event(user="alice", session=sid, images=True, text=text)
        self.ctx.sessions[event.sid] = event.session
        return event

    def decode(self, value):
        return json.loads(value) if isinstance(value, str) else value

    def no_effect(self):
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_prepare_has_no_work_and_never_binds_a_future_action(self):
        event = self.event()
        tool = self.plugin.tools(event)[0]
        before = deepcopy(self.plugin.repo.state(self.plugin.owner(event)))
        first = self.decode(await tool.execute(
            event, action="prepare", operation="generate", features=["director"]
        ))
        second = self.decode(await tool.execute(
            event, action="prepare", operation="generate", features=["sampling"]
        ))
        self.assertTrue(first["说明"].startswith("这一步只给"))
        self.assertEqual(second["参数组"], ["sampling"])
        self.assertNotIn("references", {item["字段"] for item in second["字段"]})
        self.assertIn("steps", {item["字段"] for item in second["字段"]})
        self.assertEqual(before, self.plugin.repo.state(self.plugin.owner(event)))
        self.no_effect()

    async def test_preview_cannot_be_downgraded_after_numeric_coercion(self):
        for value in (False, 0, "false", "0"):
            with self.subTest(value=value):
                event = self.event("只预览，用 NAI 画猫")
                result = self.decode(await self.plugin.tools(event)[0].execute(
                    event, action="generate", params={"prompt": "a cat", "preview": value}
                ))
                self.assertEqual(result["状态"], "参数不对", result)
                self.no_effect()

    async def test_unmentioned_preview_plans_and_never_submits(self):
        event = self.event()
        tool = self.plugin.tools(event)[0]
        before = deepcopy(self.plugin.repo.state(self.plugin.owner(event)))
        with patch.object(
            self.plugin, "_generate_recipe", new=AsyncMock(side_effect=AssertionError("submit"))
        ):
            result = self.decode(await tool.execute(
                event, action="generate", params={"prompt": "a cat", "preview": True}
            ))
        self.assertEqual(result["状态"], "预览", result)
        self.assertIn("费用", result)
        self.assertEqual(before, self.plugin.repo.state(self.plugin.owner(event)))
        self.no_effect()

    async def test_results_share_exact_definitions_and_order_for_all_request_types(self):
        expected = None
        counts = set()
        for text in ("正常聊天", "用 NAI 画猫", "不要用 NAI", "改成侧脸"):
            event = self.event(text)
            if text == "改成侧脸":
                sid = "nai-fixed-reply"
                self.plugin.repo.remember_sent(event.sid, sid)
                from core.chat.message_elements import Reply, Text
                event.messages[-1].chain = [Reply(message_id=sid), Text(text)]
            request = LLMRequest(tool_set=ToolSet())
            await self.plugin.ensure_tools(event, request, TagSet())
            await self.plugin.inject(event, request, TagSet())
            tool = request.tool_set.get("nai")
            value = (
                json.dumps(tool.get_schema(), ensure_ascii=False, sort_keys=True),
                [item.name for item in request.tool_set.tools],
            )
            if expected is None:
                expected = value
            self.assertEqual(expected, value)
            self.assertFalse(any(item.name.startswith("nai_studio") for item in request.system_prompt))
            counts.add(len(tool.get_schema().get("description", "")))
        self.assertEqual(len(counts), 1)
        self.no_effect()

    async def test_gallery_identifier_only_never_authorizes_any_new_picture(self):
        for handle in ("nai-12345678", "NAI-4fe32abc", "nai-" + "a" * 32):
            event = self.event("把 " + handle + " 放大")
            self.assertEqual(self.plugin.route(event)[0], "silent")
            tool = self.plugin.tools(event)[0]
            self.assertEqual(len(tool.IMAGE_ACTIONS), 9)
            for action in tool.IMAGE_ACTIONS:
                with self.subTest(handle=handle, action=action), patch.object(
                    self.plugin, "nai_" + action, new_callable=AsyncMock
                ) as handler:
                    result = self.decode(await tool.execute(event, action=action, params={"image": handle}))
                    self.assertIn("没有点名", result["说明"])
                    handler.assert_not_awaited()
        self.assertEqual(self.plugin.route(self.event("用 NAI 放大 nai-12345678"))[0], "explicit")
        self.no_effect()

    async def test_each_action_both_formats_and_rejection(self):
        event = self.event("用 NAI 画一张")
        tool = self.plugin.tools(event)[0]
        self.assertEqual(len(tool.parts), 22)
        for action in tool.parts:
            guide = self.decode(await tool.execute(event, action="prepare", params={"operation": action}))
            args = guide["示例"]["params"]
            with self.subTest(action=action), patch.object(
                self.plugin, "nai_" + action, new=AsyncMock(return_value={"状态": "到达处理函数"})
            ) as handler:
                for channel in (args, {"params": args}):
                    result = await tool.execute(event, action=action, **channel)
                    self.assertEqual(self.decode(result)["状态"], "到达处理函数", result)
                    handler.assert_awaited_with(event, **args)
                result = await tool.execute(event, action=action, params={"unknown_option": 1})
                self.assertEqual(self.decode(result)["原因码"], "unknown_field")
                self.assertEqual(handler.await_count, 2)
        self.no_effect()

    async def test_recipe_preview_matches_submitted_request(self):
        event = self.event("用 NAI 按方案画一张")
        caller = self.plugin.invocations.capture(event).context.caller
        recipe = self.plugin.recipe_service.save(caller, "tree", ImageRequest(model="nai4", prompt="a tree"))
        tool = self.plugin.tools(event)[0]
        args = {"recipe": recipe.id, "quality": "crisp detail", "raw": False, "overrides": {"seed": 0}}
        facts = self.decode(await tool.execute(event, action="generate", params=args, preview=True))
        self.assertEqual(facts["状态"], "预览", facts)
        self.assertFalse(facts["套用"]["raw"])
        self.assertEqual(facts["正向"].count("crisp detail"), 1)
        self.no_effect()
        sent = self.decode(await tool.execute(event, action="generate", params=args))
        self.assertEqual(sent["状态"], "已提交", sent)
        job, = self.plugin.repo.jobs()
        self.assertEqual(job["request"]["prompt"], facts["正向"])
        self.assertFalse(job["raw"])
        self.plugin.client.generate.assert_not_awaited()

    async def test_trusted_first_turn_can_submit_while_unsigned_typeand_continuation_cannot(self):
        source = self.event()
        origin = await self.plugin.invocations.stored_origin(self.plugin.invocations.capture(source))
        child = delegation.child_event(source)
        lease = DelegationLease(self.plugin.invocations, origin, delegation.TASK)
        successful = self.decode(await DelegatedNaiTool(self.plugin.tools(source)[0], lease).execute(
            child, action="generate", prompt="a cat"
        ))
        self.assertEqual(successful["状态"], "已提交")
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        self.ctx.send_message_chain.assert_not_awaited()
        child.agent_session.data["subagent"]["turn"] = 2
        rejected = self.decode(await DelegatedNaiTool(self.plugin.tools(source)[0], lease).execute(
            child, action="generate", params={"prompt": "a cat"}
        ))
        self.assertNotEqual(rejected["状态"], "已提交")
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        self.plugin.client.generate.assert_not_awaited()


class CatalogMatrix(unittest.TestCase):
    def test_switches_and_effects(self):
        for switches in product((False, True), repeat=6):
            enabled, allowed, extra, enhance, ai, tags = switches
            specs = tool_specs(enabled=enabled, allowlisted=allowed, batch=3, automatic=True,
                               models=("nai4", "nai5"), extra_effects=extra, enhance=enhance,
                               ai_upscale=ai, tag_lookup=tags)
            entry = project_spec(specs)
            actions = entry.properties["action"]["enum"]
            self.assertEqual(set(entry.properties), {"action", "params"})
            self.assertEqual("sample" in actions, enabled and allowed)
            self.assertEqual("tags" in actions, enabled and tags)
            self.assertEqual("ai_upscale" in actions, enabled and ai)
            if not enabled:
                self.assertNotIn("generate", actions)
                continue
            scope = ToolScope()
            def lookup(**options):
                return prepare_result(options, specs, scope)
            guide = lookup(operation="generate", features=["all"])
            self.assertEqual("enhance" in {f["字段"] for f in guide["字段"]}, enhance)
            effects = next(s for s in specs if s.name == "nai_augment").properties["effect"]["enum"]
            self.assertEqual(len(effects), 7 if extra else 3)
            for effect in effects:
                guide = lookup(operation="augment", effect_name=effect)
                keys = {item["字段"] for item in guide["字段"]}
                self.assertEqual("mood" in keys, effect == "emotion")
                self.assertEqual("defry" in keys, effect in {"emotion", "colorize"})
                validate_call("augment", guide["示例"]["params"], specs, scope)
            self.assertFalse(any(item["字段"] == "effect" for item in lookup(operation="find")["字段"]))

    def test_targeted_fields_and_invalid_combinations(self):
        specs = tool_specs(enabled=True, allowlisted=True, batch=2, automatic=True, models=("nai4",))
        scope = ToolScope()
        guide = prepare_result({"operation": "generate", "fields": ["characters", "references"]}, specs, scope)
        self.assertEqual({item["字段"] for item in guide["字段"]}, {"characters", "references"})
        guide = prepare_result({"operation": "recipes", "subaction": "delete"}, specs, scope)
        self.assertEqual({item["字段"] for item in guide["字段"] if item.get("必填")}, {"recipe", "revision"})
        for action, args in (("cancel", {}), ("cancel", {"all": False}), ("cancel", {"task_id": " "}),
                             ("cancel", {"task_id": "id", "index": 1}), ("presets", {"query": "a" * 121}),
                             ("reroll", {"count": 2}), ("reroll", {"image": "x", "count": 3}),
                             ("outpaint", {"prompt": "x" * 4001}), ("inpaint", {"prompt": "x", "mask": "id"}),
                             ("recipes", {"recipe_action": "delete", "recipe": "x"}),
                             ("generate", {"recipe": "x", "overrides": {"bad": 1}}),
                             ("generate", {"recipe": "x", "recipe_mode": "custom"}),
                             ("generate", {"prompt": " ", "preview": True})):
            with self.subTest(action=action, args=list(args)), self.assertRaises(ValueError):
                validate_call(action, args, specs, scope)
