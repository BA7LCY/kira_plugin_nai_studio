"""按需定义的投影、越界、隔离和真实 Kira 接线回归；全部使用合成数据。"""

import json
import math
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import test_kira_invocation as delegation
import test_studio as fixtures
from core.agent.agent_executor import AgentExecutionContext
from core.agent.base_agent_executor import BaseAgentExecutor
from core.agent.config import AgentExecutionConfig
from core.agent.im_tool_executor import IMToolExecutor
from core.agent.message import OpenAIMessage
from core.agent.subagent_executor import SubAgentExecutionContext, SubAgentToolExecutor
from core.agent.tool import ToolSet
from core.provider import LLMRequest, LLMResponse
from core.tag import TagSet
from kira_plugin_nai_studio.core.invocation import CallerIdentity, DeliveryTarget, InvocationContext
from kira_plugin_nai_studio.core.tool_catalog import tool_specs, tool_templates
from kira_plugin_nai_studio.core.tool_discovery import (
    FEATURE_FIELDS,
    ScopeMemory,
    ToolScope,
    infer_scope,
    operation_spec,
    prepare_scope,
    project_spec,
    reject_identity_fields,
    source_specs,
    validate_call,
    validate_value,
)
from kira_plugin_nai_studio.main import NaiStudio, StudioTool


def catalog(**overrides):
    options = dict(
        enabled=True,
        allowlisted=True,
        batch=4,
        automatic=False,
        models=("nai4", "nai4c", "nai5", "nai5c", "nai5m"),
    )
    options.update(overrides)
    return tool_specs(**options)


def test_shared_templates_do_not_share_exposed_parameters():
    options = dict(enabled=True, allowlisted=True, batch=4, automatic=False,
                   models=("nai4", "nai5"), extra_effects=False, enhance=False, ai_upscale=False)
    templates = tool_templates(**options)
    assert tool_templates(**options) is templates
    scope = infer_scope("NAI 生图", active=True)
    spec = project_spec(templates, scope)
    first = StudioTool(None, spec.name, spec.description, spec.properties, spec.required).get_schema()
    first["parameters"]["properties"]["model"]["enum"].append("伪造权限")
    fresh = project_spec(templates, scope)
    second = StudioTool(None, fresh.name, fresh.description, fresh.properties, fresh.required).get_schema()
    assert "伪造权限" not in second["parameters"]["properties"]["model"]["enum"]
    assert tool_templates(**{**options, "models": ("nai4",)}) is not templates
    assert not any(x.name == "nai_ai_upscale" for x in templates)
    assert any(x.name == "nai_ai_upscale" for x in tool_templates(**{**options, "ai_upscale": True}))


def invocation(user="alice", request="turn-one", agent=None):
    return InvocationContext(
        CallerIdentity("qq", user, "qq:gm:room", "room-id"),
        DeliveryTarget("qq:gm:room", "room-id"),
        request,
        "delegated" if agent else "direct",
        agent,
    )


class DiscoveryProjectionTests(unittest.TestCase):
    def setUp(self):
        self.specs = catalog()
        self.source = source_specs(self.specs)

    def test_unmentioned_turn_only_has_prepare_and_no_drawing_fields(self):
        spec = project_spec(self.specs, infer_scope("正常聊一句", active=False))
        self.assertEqual(spec.properties["action"]["enum"], ["prepare"])
        self.assertNotIn("prompt", spec.properties)
        self.assertNotIn("director", spec.properties)
        self.assertEqual(set(spec.properties["operation"]["enum"]), set(self.source))
        self.assertNotIn("备用", spec.description)
        self.assertNotIn("Danbooru", spec.description)

    def test_unmentioned_turn_names_danbooru_and_still_only_prepares(self):
        specs = catalog(tag_lookup=True)
        self.assertIn("tags", source_specs(specs))
        scope = infer_scope(
            "帮我查一下这几个词在 Danbooru 上有没有：silver hair, ahoge", active=False
        )
        spec = project_spec(specs, scope)
        self.assertEqual(spec.properties["action"]["enum"], ["prepare"])
        self.assertIn("Danbooru", spec.description)
        self.assertIn("tags", spec.properties["operation"]["enum"])

    def test_named_generation_has_core_but_no_unrequested_groups(self):
        scope = infer_scope("用 NAI 画一张两个人的图", active=True)
        spec = project_spec(self.specs, scope)
        self.assertEqual(scope.operation, "generate")
        self.assertEqual(spec.properties["action"]["enum"], ["prepare", "generate"])
        self.assertIn("characters", spec.properties)
        self.assertNotIn("steps", spec.properties)
        self.assertNotIn("director", spec.properties)
        self.assertNotIn("recipe", spec.properties)

    def test_named_short_generation_terms_load_without_prepare(self):
        for text in ("用 NAI 生图：成年人物肖像", "用 NovelAI 绘图", "NAI 生图"):
            with self.subTest(text=text):
                scope = infer_scope(text, active=True)
                self.assertEqual(scope.operation, "generate")
                self.assertIn(
                    "generate", project_spec(self.specs, scope).properties["action"]["enum"]
                )

    def test_named_requested_groups_are_present_without_management_misclassification(self):
        for text in ("用 nai5 的画风和精准参考画一张", "draw with preset and fragments using NAI"):
            with self.subTest(text=text):
                scope = infer_scope(text, active=True)
                self.assertEqual(scope.operation, "generate")
                self.assertIn("preset", scope.features)
        scope = infer_scope("用 nai5 精准参考画一张，18 步，CFG 4", active=True)
        self.assertTrue({"director", "sampling"} <= scope.features)
        self.assertIn("references", project_spec(self.specs, scope).properties)

    def test_english_fields_and_tag_substrings_do_not_become_operations(self):
        for text in (
            "用 NAI draw 一张成年人物肖像",
            "用 NAI 画一张，selected_fields=steps",
            "用 NAI 画一个用 viewfinder 拍照的成年角色",
            "用 NAI 画一张 emotionless 的成年人物肖像",
        ):
            with self.subTest(text=text):
                scope = infer_scope(text, active=True)
                self.assertEqual(scope.operation, "generate")
                self.assertNotIn("quality", scope.features)
        self.assertIn(
            "recipe", infer_scope("用 NAI 画一张，selected_fields=steps", active=True).features
        )
        self.assertIn("quality", infer_scope("用 NAI 画一张，画质 raw", active=True).features)

    def test_numeric_step_request_loads_sampling_without_a_cfg_keyword(self):
        scope = infer_scope("用 NAI 画一张，18 步", active=True)
        self.assertEqual(scope.operation, "generate")
        self.assertIn("sampling", scope.features)
        self.assertIn("steps", project_spec(self.specs, scope).properties)

    def test_help_does_not_load_a_paid_operation_even_when_it_names_an_effect(self):
        for text in ("NAI 怎么用来去背景", "介绍一下 NAI 的生图功能", "NAI 工具定义有哪些功能"):
            with self.subTest(text=text):
                self.assertEqual(infer_scope(text, active=True).operation, "")

    def test_nai_name_is_not_the_ai_upscale_keyword(self):
        self.assertEqual(infer_scope("用 NAI 放大这张", active=True).operation, "upscale")
        self.assertEqual(infer_scope("用 NAI AI超分放大这张", active=True).operation, "ai_upscale")
        self.assertEqual(infer_scope("用 NAI 改这张图", active=True).operation, "edit")

    def test_recent_gallery_and_negated_generation_route_without_drawing(self):
        cases = (
            ("用 nai 看一下图库最近几张图的编号和尺寸，只看，不要生成", "find", True),
            ("用 nai 列一下图库最新三张图的编号和尺寸", "find", False),
            ("用 nai 只看看，不要生成。", "", True),
            ("用 nai 不要生成，只预览报价。", "generate", True),
            ("用 nai 列出素材，不要出图。", "assets", True),
            ("用 nai 用图库编号 nai-12345678 改图，只预览。", "edit", True),
        )
        for text, operation, preview in cases:
            with self.subTest(text=text):
                scope = infer_scope(text, active=True)
                self.assertEqual(scope.operation, operation)
                self.assertEqual(scope.preview_only, preview)

    def test_preview_only_is_retained_for_unmentioned_and_prepared_turns(self):
        for text in (
            "不要生成：用 nai5 画一张",
            "先别画，用 nai 预览一下",
            "只预览，不要出图",
        ):
            with self.subTest(text=text):
                scope = infer_scope(text, active=False)
                self.assertTrue(scope.preview_only)
                ready = prepare_scope({"operation": "generate"}, self.specs, scope)
                self.assertTrue(ready.preview_only)
                preview_enum = project_spec(self.specs, ready).properties["preview"]["enum"]
                self.assertIn(True, preview_enum)
                self.assertIn(False, preview_enum)
        self.assertFalse(infer_scope("不要预览，直接用 NAI 画一张", active=True).preview_only)

    def test_preview_together_with_a_real_generation_means_draw_now(self):
        for text in ("先预览，用 NAI 画一张", "用 nai 预览一下，然后直接出图"):
            with self.subTest(text=text):
                self.assertFalse(infer_scope(text, active=True).preview_only)
        for text in ("不是预览，直接用 NAI 画一张", "不要预览，直接用 NAI 画一张"):
            with self.subTest(text=text):
                self.assertFalse(infer_scope(text, active=True).preview_only)

    def test_prepare_accumulates_groups_for_same_operation_but_clears_on_switch(self):
        first = prepare_scope(
            {"operation": "generate", "features": ["director"]}, self.specs, ToolScope()
        )
        second = prepare_scope({"features": ["sampling"]}, self.specs, first)
        self.assertEqual(second.features, frozenset({"director", "sampling"}))
        other = prepare_scope({"operation": "status"}, self.specs, second)
        self.assertFalse(other.features)
        self.assertNotIn("director", project_spec(self.specs, other).properties)

    def test_prepare_does_not_accept_drawing_or_unknown_control_fields(self):
        for body in (
            {"operation": "generate", "prompt": "a tree"},
            {"operation": "generate", "features": "all"},
            {"operation": "generate", "features": ["unknown"]},
            {"operation": "absent"},
            {"operation": "tasks", "features": ["sampling"]},
        ):
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    prepare_scope(body, self.specs, ToolScope())

    def test_every_source_operation_keeps_every_property_when_fully_requested(self):
        before = deepcopy(self.specs)
        for action, spec in self.source.items():
            with self.subTest(action=action):
                features = (
                    frozenset(FEATURE_FIELDS) if action in {"generate", "edit"} else frozenset()
                )
                selected = operation_spec(spec, ToolScope(action, features))
                self.assertEqual(set(selected.properties), set(spec.properties))
                self.assertEqual(selected.required, spec.required)
        self.assertEqual(self.specs, before)

    def test_expanded_current_capabilities_keep_optional_fields_and_do_not_add_fake_arguments(self):
        specs = catalog(extra_effects=True, enhance=True, ai_upscale=True)
        scoped = prepare_scope({"operation": "generate", "features": ["all"]}, specs, ToolScope())
        properties = project_spec(specs, scoped).properties
        self.assertIn("enhance", properties)
        self.assertNotIn("negative", properties)
        self.assertIn(
            "ai_upscale", project_spec(specs, ToolScope()).properties["operation"]["enum"]
        )
        self.assertNotIn(
            "ai_upscale", project_spec(self.specs, ToolScope()).properties["operation"]["enum"]
        )
        self.assertNotIn(
            "enhance",
            project_spec(self.specs, ToolScope("generate", frozenset({"enhance"}))).properties,
        )

    def test_bg_removal_does_not_carry_emotion_fields_or_list(self):
        scope = prepare_scope(
            {"operation": "augment", "effect_name": "bg-removal"}, self.specs, ToolScope()
        )
        spec = project_spec(self.specs, scope)
        self.assertEqual(spec.properties["effect"]["enum"], ["bg-removal"])
        self.assertTrue({"mood", "defry", "prompt"}.isdisjoint(spec.properties))
        self.assertNotIn("happy", json.dumps(spec.properties))
        self.assertIn("emotion", spec.properties["effect_name"]["enum"])
        changed = prepare_scope({"effect_name": "emotion"}, self.specs, scope)
        self.assertIn("mood", project_spec(self.specs, changed).properties)

    def test_runtime_accepts_only_loaded_fields_and_source_action(self):
        scope = ToolScope("generate")
        validate_call("generate", {"prompt": "a tree", "count": 1}, self.specs, scope)
        for action, body in (
            ("generate", {"prompt": "a tree", "steps": 18}),
            ("status", {}),
            ("nai_generate", {}),
            ("generate", {"prompt": "a tree", "operation": "generate"}),
        ):
            with self.subTest(action=action, body=body):
                with self.assertRaises(ValueError):
                    validate_call(action, body, self.specs, scope)
        scope = prepare_scope(
            {"operation": "generate", "features": ["sampling"]}, self.specs, scope
        )
        validate_call("generate", {"prompt": "a tree", "steps": 18}, self.specs, scope)

    def test_numeric_types_bounds_and_finiteness_are_not_weakened_by_projection(self):
        for value in (True, "18", math.inf, math.nan, 10**1000, 0, 5):
            with self.subTest(value=str(value)[:35]):
                with self.assertRaises(ValueError):
                    validate_value(value, {"type": "integer", "minimum": 1, "maximum": 4}, "count")
        validate_value(4, {"type": "integer", "minimum": 1, "maximum": 4}, "count")
        validate_value(False, {"type": "boolean"}, "preview")

    def test_source_aliases_and_nested_reference_contracts_remain_valid(self):
        scope = ToolScope("generate", frozenset({"director", "vibe"}))
        validate_call(
            "generate",
            {
                "model": "nai-diffusion-4-5-full",
                "vibe_refs": "all",
                "references": [{"image_index": 2, "fidelity": 0.7}],
            },
            self.specs,
            scope,
        )
        for body in (
            {"director": [{"image_index": True}]},
            {"director": [{"image_index": 17}]},
            {"director": [{"nonexistent": 1}]},
            {"vibe_refs": "latest"},
        ):
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    validate_call("generate", body, self.specs, scope)

    def test_recursive_identity_fields_are_rejected_even_in_open_recipe_objects(self):
        for body in (
            {"owner": "bob"},
            {"overrides": {"caller": {"user_id": "bob"}}},
            {"inputs": [{"_nai_lease": "x"}]},
            {"director": [{"delivery_sid": "other"}]},
        ):
            with self.subTest(body=body):
                with self.assertRaisesRegex(ValueError, "身份"):
                    reject_identity_fields(body)
        reject_identity_fields({"overrides": {"steps": 0, "variety_plus": False, "prompt": ""}})

    def test_disabled_generation_cannot_be_prepared(self):
        specs = catalog(enabled=False, allowlisted=False)
        self.assertNotIn(
            "generate", project_spec(specs, ToolScope()).properties["operation"]["enum"]
        )
        with self.assertRaises(ValueError):
            prepare_scope({"operation": "generate"}, specs, ToolScope())
        self.assertIn("status", project_spec(specs, ToolScope()).properties["operation"]["enum"])

    def test_compact_common_schemas_have_bounded_size(self):
        for scope, limit in (
            (ToolScope(), 2500),
            (ToolScope("generate"), 4000),
            (ToolScope("augment", effect="bg-removal"), 2500),
        ):
            with self.subTest(scope=scope):
                spec = project_spec(self.specs, scope)
                payload = {
                    "name": spec.name,
                    "description": spec.description,
                    "properties": spec.properties,
                }
                self.assertLess(
                    len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()),
                    limit,
                )


class ScopeMemoryTests(unittest.TestCase):
    def test_complete_context_and_input_isolation(self):
        memory = ScopeMemory()
        context = invocation()
        scope = ToolScope("generate", frozenset({"director"}))
        memory.put(context, "hello", scope)
        self.assertEqual(memory.get(context, "hello"), scope)
        for other in (
            invocation(user="bob"),
            invocation(request="turn-two"),
            invocation(agent="one"),
            invocation(agent="two"),
            replace(context, caller=CallerIdentity("discord", "alice", "qq:gm:room", "room-id")),
        ):
            self.assertIsNone(memory.get(other, "hello"))
        self.assertIsNone(memory.get(context, "changed message"))
        self.assertIsNone(memory.get(context, "hello"))

    def test_lru_ttl_final_result_and_clear(self):
        now = [0.0]
        memory = ScopeMemory(clock=lambda: now[0], ttl=5, limit=2)
        first, second, third = (invocation(request=str(number)) for number in (1, 2, 3))
        memory.put(first, "x", ToolScope("generate"))
        memory.put(second, "x", ToolScope("tasks"))
        memory.get(first, "x")
        memory.put(third, "x", ToolScope("status"))
        self.assertIsNone(memory.get(second, "x"))
        memory.discard_request(first.request_id)
        self.assertIsNone(memory.get(first, "x"))
        now[0] = 5
        self.assertIsNone(memory.get(third, "x"))
        memory.put(first, "x", ToolScope("generate"))
        memory.clear()
        self.assertIsNone(memory.get(first, "x"))


class DiscoveryIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("不应调用图片接口"))

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def batch(self, text="正常聊一句", user="alice"):
        batch = fixtures.event(user=user, text=text)
        self.ctx.sessions[batch.sid] = batch.session
        return batch

    async def test_plain_turns_get_no_drawing_tools_and_no_debug_logs(self):
        """没点名、也没回复插件消息：连注册好的入口都收回去，而且不刷 DEBUG。"""
        access = self.plugin.plugin_cfg["access"]
        access["mode"] = "public"
        with self.assertNoLogs("plugin", level="DEBUG"):
            for user, model in (("alice", "nai4"), ("bob", "nai5"), ("alice", "nai4")):
                access["default_family"] = model
                batch = self.batch(user=user)
                request = LLMRequest(tool_set=ToolSet(self.plugin.tools(batch)))
                await self.plugin.ensure_tools(batch, request, TagSet())
                await self.plugin.inject(batch, request, TagSet())
                self.assertNotIn("nai", request.tool_set)

    async def test_replying_to_our_own_message_still_gets_the_tools(self):
        """回复插件自己发的消息也算点名，改参数不用再打一遍 nai。"""
        batch = self.batch(text="改成侧一点的角度")
        self.plugin.repo.remember_sent(batch.sid, "nai-sent-gate")
        message = batch.messages[-1]
        message.chain = [fixtures.Reply(message_id="nai-sent-gate"), *message.chain]
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(batch, request, TagSet())
        self.assertIn("nai", request.tool_set)

    async def test_tool_block_log_names_the_tool_that_changed(self):
        """缓存断点排查要能点名：变的是哪个工具，不是只报整块指纹。"""
        batch = self.batch(text="用 nai 看看")
        first = LLMRequest(tool_set=ToolSet(self.plugin.tools(batch)))
        with self.assertLogs("plugin", level="DEBUG") as captured:
            self.plugin.log_tool_block(batch, first, completed=False)
        self.assertTrue(any("首次" in record.getMessage() for record in captured.records))

        second = LLMRequest(tool_set=ToolSet(self.plugin.tools(batch)))
        second.tool_set.get("nai").description = "换了一段说明"
        with self.assertLogs("plugin", level="DEBUG") as captured:
            self.plugin.log_tool_block(batch, second, completed=True)
        self.assertTrue(any("变化=nai" in record.getMessage() for record in captured.records))

    async def test_named_and_reply_routes_still_log_at_info(self):
        named = self.batch("用 nai 看接口状态")
        quoted = self.batch("看接口状态")
        self.plugin.repo.remember_sent(quoted.sid, "nai-sent-test")
        message = quoted.messages[-1]
        message.chain = [fixtures.Reply(message_id="nai-sent-test"), *message.chain]
        with self.assertLogs("plugin", level="INFO") as captured:
            for batch in (named, quoted):
                request = LLMRequest(tool_set=ToolSet())
                await self.plugin.inject(batch, request, TagSet())
                action = request.tool_set.get("nai").parameters["properties"]["action"]
                self.assertEqual(action["enum"], ["prepare", "status"])
        self.assertEqual(
            [record.getMessage() for record in captured.records],
            ["route=explicit model=nai4 tools=1", "route=reply model=nai4 tools=1"],
        )

    async def test_prepare_is_metadata_only_and_next_real_hook_exposes_the_requested_group(self):
        batch = self.batch(text="用 nai 看看")
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(batch, request, TagSet())
        tool = request.tool_set.get("nai")
        self.assertEqual(tool.parameters["properties"]["action"]["enum"], ["prepare"])
        before = deepcopy(self.plugin.repo.state(self.plugin.owner(batch)))
        ready = json.loads(
            await tool.execute(batch, action="prepare", operation="generate", features=["director"])
        )
        self.assertEqual(ready["状态"], "已准备")
        self.assertEqual(self.plugin.repo.state(self.plugin.owner(batch)), before)
        self.assertEqual(self.plugin.repo.jobs(), [])
        await self.plugin.ensure_tools(batch, request, TagSet())
        schema = request.tool_set.get("nai").get_schema()
        self.assertIn("references", schema["parameters"]["properties"])
        self.assertEqual(
            schema["parameters"]["properties"]["action"]["enum"], ["prepare", "generate"]
        )
        self.plugin.client.generate.assert_not_awaited()

    async def test_same_object_cannot_replay_loading_into_another_user_or_turn(self):
        batch = self.batch()
        tool = self.plugin.tools(batch)[0]
        await tool.execute(batch, action="prepare", operation="generate", features=["sampling"])
        self.assertIn("steps", self.plugin.tools(batch)[0].parameters["properties"])
        for fresh in (self.batch(user="bob"), self.batch(), self.batch(text="另一条消息")):
            with self.subTest(user=self.plugin.sender(fresh).user_id):
                self.assertEqual(
                    self.plugin.tools(fresh)[0].parameters["properties"]["action"]["enum"],
                    ["prepare"],
                )
                result = await tool.execute(fresh, action="generate", prompt="a tree")
                self.assertIn("本轮", result)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_reused_object_rechecks_current_permission_and_refreshes_on_rejection(self):
        batch = self.batch(text="用 NAI 画一张")
        tool = self.plugin.tools(batch)[0]
        self.assertIn("nai5", tool.parameters["properties"]["model"]["enum"])
        self.plugin.plugin_cfg["access"]["allowlist"] = []
        result = await tool.execute(
            batch, action="generate", prompt="a tree", model="nai5", preview=True
        )
        self.assertIn("模型不在可选范围", result)
        self.assertNotIn("nai5", tool.parameters["properties"]["model"]["enum"])
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_preview_only_defaults_to_preview_but_an_explicit_false_wins(self):
        batch = self.batch(text="只预览，不要生成：用 NAI 画一张")
        seen = []

        async def fake_generate(event, **kwargs):
            seen.append(kwargs)
            return {"状态": "预览" if kwargs.get("preview") else "已提交", "张数": 0}

        self.plugin.nai_generate = fake_generate
        tool = self.plugin.tools(batch)[0]
        result = await tool.execute(batch, action="generate", prompt="a tree")
        self.assertTrue(seen[-1]["preview"])
        self.assertEqual(result["状态"], "预览")
        result = await tool.execute(batch, action="generate", prompt="a tree", preview=False)
        self.assertFalse(seen[-1]["preview"])
        self.assertEqual(result["状态"], "已提交")
        await tool.execute(batch, action="prepare", operation="upscale")
        result = await tool.execute(batch, action="upscale")
        self.assertIn("不会提交", result)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_model_defaults_to_the_setting_when_the_user_names_nothing(self):
        self.plugin.plugin_cfg["access"]["default_family"] = "nai4"
        seen = []

        async def fake_generate(event, **kwargs):
            seen.append(kwargs)
            return {"状态": "预览", "张数": 0}

        self.plugin.nai_generate = fake_generate
        batch = self.batch(text="用 NAI 画一只猫")
        with self.assertLogs("plugin", level="INFO") as captured:
            await self.plugin.tools(batch)[0].execute(
                batch, action="generate", prompt="a cat", model="nai5", preview=True
            )
        self.assertEqual(seen[-1]["model"], "nai4")
        self.assertIn("按设置用 nai4", "\n".join(r.getMessage() for r in captured.records))
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_a_named_model_beats_whatever_the_assistant_filled_in(self):
        self.plugin.plugin_cfg["access"]["default_family"] = "nai4"
        self.plugin.plugin_cfg["access"]["mode"] = "public"
        seen = []

        async def fake_generate(event, **kwargs):
            seen.append(kwargs)
            return {"状态": "预览", "张数": 0}

        self.plugin.nai_generate = fake_generate
        batch = self.batch(text="用 nai5 画一只猫")
        with self.assertLogs("plugin", level="INFO") as captured:
            await self.plugin.tools(batch)[0].execute(
                batch, action="generate", prompt="a cat", model="nai4", preview=True
            )
        self.assertEqual(seen[-1]["model"], "nai5")
        self.assertIn("按用户说的来", "\n".join(r.getMessage() for r in captured.records))

    async def test_recalling_the_last_settings_keeps_its_model(self):
        seen = []

        async def fake_generate(event, **kwargs):
            seen.append(kwargs)
            return {"状态": "预览", "张数": 0}

        self.plugin.nai_generate = fake_generate
        batch = self.batch(text="用 NAI 再画一张")
        self.plugin.plugin_cfg["access"]["default_family"] = "nai4"
        await self.plugin.tools(batch)[0].execute(
            batch, action="generate", prompt="a cat", model="nai5", recall=True, preview=True
        )
        self.assertEqual(seen[-1]["model"], "nai5")
        self.plugin.client.generate.assert_not_awaited()

    async def test_unloaded_unknown_and_forged_fields_never_reach_business(self):
        batch = self.batch(text="用 NAI 画一张")
        # steps 属于 sampling 组，现在会按 T3-b 补齐加载，不再算非法字段；
        # 这里只留真正不属于任何参数组的字段、伪造身份字段和未知动作。
        for kwargs in (
            {"action": "generate", "prompt": "a tree", "colour": "red"},
            {"action": "generate", "prompt": "a tree", "owner": "bob"},
            {"action": "prepare", "operation": "generate", "overrides": {"caller": "bob"}},
            {"action": "colour"},
        ):
            with self.subTest(kwargs=kwargs):
                result = await self.plugin.tools(batch)[0].execute(batch, **kwargs)
                self.assertIn("参数不对", json.dumps(result, ensure_ascii=False))
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def offline_loop(self, batch, tool=None):
        """直接运行 Kira 原生循环；没有自造每步注入或序列化钩子。"""
        responses = [
            {"action": "prepare", "operation": "generate", "features": ["sampling"]},
            {
                "action": "generate",
                "prompt": "a tree",
                "model": "nai4",
                "steps": 18,
                "preview": True,
            },
        ]
        snapshots = []

        class OfflineModel:
            model = SimpleNamespace(provider_name="offline-fixture", model_name="scope-loop")

            async def chat(self, request):
                snapshots.append(deepcopy(request.tools))
                if len(snapshots) <= len(responses):
                    index = len(snapshots) - 1
                    return LLMResponse(
                        "",
                        tool_calls=[
                            {
                                "id": f"fixture-{index}",
                                "type": "function",
                                "function": {
                                    "name": "nai",
                                    "arguments": json.dumps(responses[index]),
                                },
                            }
                        ],
                    )
                return LLMResponse("预览完成")

        request = LLMRequest(tool_set=ToolSet([tool] if tool else []))
        if tool is None:
            await self.plugin.inject(batch, request, TagSet())
            context = AgentExecutionContext(
                event=batch, messages=[OpenAIMessage(role="user", content="请画一棵树")]
            )
            executor = IMToolExecutor(batch)
        else:
            context = SubAgentExecutionContext(
                event=batch, messages=[OpenAIMessage(role="user", content=tool.lease.task)]
            )
            executor = SubAgentToolExecutor(context)
        loop = BaseAgentExecutor(
            [OfflineModel()],
            context=context,
            request=request,
            tool_executor=executor,
            config=AgentExecutionConfig(max_steps=4),
        )
        results = [result async for result in loop.run()]
        self.assertEqual(len(results), 3)
        self.assertTrue(all(result.state == "success" for result in results))
        self.assertEqual(len(snapshots), 3)
        first = snapshots[0][0]["function"]["parameters"]["properties"]
        second = snapshots[1][0]["function"]["parameters"]["properties"]
        self.assertNotIn("steps", first)
        self.assertIn("steps", second)
        self.assertEqual(second["action"]["enum"], ["prepare", "generate"])
        self.assertEqual(
            json.loads(results[0].llm_response.tool_results[0]["content"])["状态"], "已准备"
        )
        preview = json.loads(results[1].llm_response.tool_results[0]["content"])
        self.assertEqual(preview["状态"], "预览", preview)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
        return snapshots

    async def test_native_kira_root_loop_loads_then_uses_schema_without_reinjecting(self):
        snapshots = await self.offline_loop(self.batch(text="用 nai 看看"))
        self.assertEqual(
            snapshots[0][0]["function"]["parameters"]["properties"]["action"]["enum"], ["prepare"]
        )

    async def test_native_kira_child_loop_keeps_fresh_view_scope_and_original_caller(self):
        source = self.batch(text="用 NAI 画一张")
        await self.plugin.tools(source)[0].execute(
            source, action="prepare", operation="generate", features=["director"]
        )
        origin = await self.plugin.invocations.stored_origin(
            self.plugin.invocations.capture(source)
        )
        task = delegation.TASK
        wrapper = delegation.DelegatedNaiTool(
            self.plugin.tools(source)[0],
            delegation.DelegationLease(self.plugin.invocations, origin, task),
        )
        child = delegation.child_event(source, "scope-child", task)
        snapshots = await self.offline_loop(child, wrapper)
        self.assertNotIn("references", snapshots[0][0]["function"]["parameters"]["properties"])
        self.assertNotIn("steps", self.plugin.tools(source)[0].parameters["properties"])
        other = delegation.DelegatedNaiTool(
            self.plugin.tools(source)[0],
            delegation.DelegationLease(self.plugin.invocations, origin, task),
        )
        self.assertNotIn("steps", other.get_schema()["parameters"]["properties"])
        self.assertEqual(wrapper.original._scope_context.caller.user_id, "alice")
        self.assertEqual(wrapper.original._scope_context.delivery.sid, source.sid)

    async def test_schema_cell_is_local_and_in_place_for_the_actual_request(self):
        batch = self.batch()
        tool = self.plugin.tools(batch)[0]
        schema = tool.get_schema()
        other = self.plugin.tools(self.batch(user="bob"))[0].get_schema()
        await tool.execute(batch, action="prepare", operation="generate", features=["director"])
        self.assertIs(schema, tool.get_schema())
        self.assertIn("references", schema["parameters"]["properties"])
        self.assertNotIn("references", other["parameters"]["properties"])

    async def test_final_result_releases_prepared_scope(self):
        batch = self.batch()
        await self.plugin.tools(batch)[0].execute(batch, action="prepare", operation="generate")
        self.assertIn(
            "generate", self.plugin.tools(batch)[0].parameters["properties"]["action"]["enum"]
        )
        await self.plugin.clear_tool_scope(batch, "done")
        self.assertEqual(
            self.plugin.tools(batch)[0].parameters["properties"]["action"]["enum"], ["prepare"]
        )
