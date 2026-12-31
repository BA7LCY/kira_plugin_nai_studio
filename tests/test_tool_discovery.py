"""按需定义的投影、越界、隔离和真实 Kira 接线回归；全部使用合成数据。"""

import json
import math
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import test_kira_invocation as delegation
import test_studio as fixtures
from core.agent.agent_executor import AgentExecutionContext
from core.agent.base_agent_executor import BaseAgentExecutor
from core.agent.config import AgentExecutionConfig
from core.agent.im_tool_executor import IMToolExecutor
from core.agent.message import OpenAIMessage
from core.agent.subagent_executor import SubAgentExecutionContext, SubAgentToolExecutor
from core.agent.tool import ToolSet
from core.prompt_manager import PromptManager
from core.provider import LLMRequest, LLMResponse
from core.tag import TagSet
from core.workflow.src.im.context import IMBatchContext
from core.workflow.src.im.stages.assemble import AssembleRequestStage
from core.workflow.src.im.stages.request import BuildRequestStage
from kira_plugin_nai_studio.core.invocation import CallerIdentity, DeliveryTarget, InvocationContext
from kira_plugin_nai_studio.core.tool_catalog import tool_specs, tool_templates
from kira_plugin_nai_studio.core.tool_discovery import (
    FEATURE_FIELDS,
    ScopeMemory,
    ToolScope,
    field_guide,
    infer_scope,
    operation_spec,
    prepare_scope,
    prepare_scope_description,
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
    spec = project_spec(templates)
    first = StudioTool(None, spec.name, spec.description, spec.properties, spec.required).get_schema()
    first["parameters"]["properties"]["action"]["enum"].append("伪造权限")
    fresh = project_spec(templates)
    second = StudioTool(None, fresh.name, fresh.description, fresh.properties, fresh.required).get_schema()
    assert "伪造权限" not in second["parameters"]["properties"]["action"]["enum"]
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

    def test_unmentioned_turn_gets_the_same_fixed_definition(self):
        """普通聊天轮和出图轮拿到的是同一份定义，只有执行时的字段校验不同。"""
        spec = project_spec(self.specs)
        self.assertEqual(set(spec.properties["action"]["enum"]), {"prepare", *self.source})
        self.assertNotIn("prompt", spec.properties)
        self.assertNotIn("director", spec.properties)
        self.assertIn("params", spec.properties)
        self.assertEqual(set(spec.properties), {"action", "params"})
        self.assertNotIn("备用", spec.description)
        self.assertNotIn("Danbooru", spec.description)

    def test_unmentioned_turn_names_danbooru_and_still_only_prepares(self):
        specs = catalog(tag_lookup=True)
        self.assertIn("tags", source_specs(specs))
        spec = project_spec(specs)
        self.assertIn("prepare", spec.properties["action"]["enum"])
        self.assertIn("Danbooru", spec.description)
        self.assertIn("tags", spec.properties["action"]["enum"])

    def test_named_generation_does_not_narrow_the_visible_definition(self):
        """动作名全给、字段不进定义：这一轮的 scope 只决定执行时校验哪些字段。"""
        scope = infer_scope("用 NAI 画一张两个人的图", active=True)
        spec = project_spec(self.specs)
        self.assertEqual(scope.operation, "generate")
        self.assertIn("generate", spec.properties["action"]["enum"])
        self.assertNotIn("characters", spec.properties)
        selected = operation_spec(self.source["generate"], scope.for_action("generate"))
        self.assertIn("characters", selected.properties)
        self.assertNotIn("steps", selected.properties)
        self.assertNotIn("references", selected.properties)

    def test_named_short_generation_terms_load_without_prepare(self):
        for text in ("用 NAI 生图：成年人物肖像", "用 NovelAI 绘图", "NAI 生图"):
            with self.subTest(text=text):
                scope = infer_scope(text, active=True)
                self.assertEqual(scope.operation, "generate")
                self.assertIn("generate", project_spec(self.specs).properties["action"]["enum"])

    def test_named_requested_groups_are_present_without_management_misclassification(self):
        for text in ("用 nai5 的画风和精准参考画一张", "draw with preset and fragments using NAI"):
            with self.subTest(text=text):
                scope = infer_scope(text, active=True)
                self.assertEqual(scope.operation, "generate")
                self.assertIn("preset", scope.features)
        scope = infer_scope("用 nai5 精准参考画一张，18 步，CFG 4", active=True)
        self.assertTrue({"director", "sampling"} <= scope.features)
        selected = operation_spec(self.source["generate"], scope.for_action("generate"))
        self.assertIn("references", selected.properties)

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
        selected = operation_spec(self.source["generate"], scope.for_action("generate"))
        self.assertIn("steps", selected.properties)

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
                self.assertTrue(scope.preview_only)
                self.assertTrue(ready.preview_only)
                self.assertEqual(ready.operations, {"generate"})
                preview_enum = operation_spec(
                    self.source["generate"], scope.for_action("generate")
                ).properties["preview"]["enum"]
                self.assertEqual(preview_enum, [True])
        self.assertFalse(infer_scope("不要预览，直接用 NAI 画一张", active=True).preview_only)

    def test_preview_together_with_a_real_generation_means_draw_now(self):
        for text in ("先预览，用 NAI 画一张", "用 nai 预览一下，然后直接出图"):
            with self.subTest(text=text):
                self.assertFalse(infer_scope(text, active=True).preview_only)
        for text in ("不是预览，直接用 NAI 画一张", "不要预览，直接用 NAI 画一张"):
            with self.subTest(text=text):
                self.assertFalse(infer_scope(text, active=True).preview_only)

    def test_prepare_is_read_only_and_does_not_accumulate_groups(self):
        first = prepare_scope(
            {"operation": "generate", "features": ["director"]}, self.specs, ToolScope()
        )
        second = prepare_scope({"operation": "generate", "features": ["sampling"]}, self.specs, first)
        self.assertEqual(second.features, frozenset({"sampling"}))
        self.assertNotIn("references", operation_spec(self.source["generate"], second.for_action("generate")).properties)
        other = prepare_scope({"operation": "status"}, self.specs, second)
        self.assertFalse(other.features)
        self.assertEqual(other.operations, {"status"})
        self.assertNotIn(
            "references",
            operation_spec(self.source["generate"], other.for_action("generate")).properties,
        )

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
        source = source_specs(specs)
        scoped = prepare_scope({"operation": "generate", "features": ["all"]}, specs, ToolScope())
        properties = operation_spec(
            source["generate"], scoped.for_action("generate")
        ).properties
        self.assertIn("enhance", properties)
        self.assertNotIn("negative", properties)
        self.assertIn("ai_upscale", project_spec(specs).properties["action"]["enum"])
        self.assertNotIn("ai_upscale", project_spec(self.specs).properties["action"]["enum"])
        self.assertNotIn(
            "enhance",
            operation_spec(
                self.source["generate"], ToolScope("generate", frozenset({"enhance"})).for_action("generate")
            ).properties,
        )

    def test_bg_removal_does_not_carry_emotion_fields_or_list(self):
        scope = prepare_scope(
            {"operation": "augment", "effect_name": "bg-removal"}, self.specs, ToolScope()
        )
        spec = operation_spec(self.source["augment"], scope.for_action("augment"))
        self.assertEqual(spec.properties["effect"]["enum"], ["bg-removal"])
        self.assertTrue({"mood", "defry", "prompt"}.isdisjoint(spec.properties))
        self.assertNotIn("happy", json.dumps(spec.properties))
        self.assertIn("emotion", self.source["augment"].properties["effect"]["enum"])
        with self.assertRaises(ValueError):
            prepare_scope({"effect_name": "emotion"}, self.specs, scope)
        changed = prepare_scope({"operation": "augment", "effect_name": "emotion"}, self.specs, ToolScope())
        self.assertIn(
            "mood", operation_spec(self.source["augment"], changed.for_action("augment")).properties
        )

    def test_augment_effect_does_not_survive_switching_actions(self):
        scope = prepare_scope(
            {"operation": "augment", "effect_name": "bg-removal"}, self.specs, ToolScope()
        )
        switched = prepare_scope({"operation": "find"}, self.specs, scope)
        self.assertEqual(switched.effect, "")
        self.assertEqual(switched.operations, {"find"})
        with self.assertRaises(ValueError):
            prepare_scope(
                {"operation": "find", "effect_name": "bg-removal"}, self.specs, scope
            )

    def test_action_specific_field_guidance_does_not_reuse_generation_prompt(self):
        for action, expected in (
            ("generate", "完整画面描述"),
            ("edit", "只写要改变的内容"),
            ("inpaint", "圈内要改成的内容"),
            ("outpaint", "扩出来的区域"),
            ("augment", "emotion 写表情之外"),
        ):
            with self.subTest(action=action):
                spec = operation_spec(
                    self.source[action],
                    ToolScope(action, frozenset(FEATURE_FIELDS)).for_action(action),
                )
                self.assertIn(expected, spec.properties["prompt"]["description"])
        self.assertNotIn(
            "多人分别写 characters",
            operation_spec(
                self.source["inpaint"], ToolScope("inpaint").for_action("inpaint")
            ).properties["prompt"]["description"],
        )

    def test_common_management_and_image_phrases_route_to_the_right_action(self):
        for text, expected in (
            ("提取一下提示词", "inspect"),
            ("提取提示词看看如何上色", "inspect"),
            ("增强重绘", "generate"),
            ("取消生成，查标签", "cancel"),
            ("我的画风有哪些", "presets"),
            ("看看我的素材", "assets"),
            ("取消第二个", "cancel"),
            ("把上一张再发一遍", "resend"),
            ("把这张图改成夜景", "edit"),
            ("把背景去掉", "augment"),
            ("看看我的图库", "find"),
            ("还有多少张", "status"),
        ):
            with self.subTest(text=text):
                self.assertEqual(infer_scope(text, active=True).operation, expected)

    def test_schema_exposes_real_ranges_and_cancel_safety(self):
        generate = operation_spec(
            self.source["generate"], ToolScope("generate", frozenset(FEATURE_FIELDS))
        )
        self.assertEqual(generate.properties["scale"]["minimum"], 1)
        self.assertEqual(generate.properties["scale"]["maximum"], 20)
        self.assertEqual(generate.properties["strength"]["maximum"], 1)
        cancel = self.source["cancel"]
        self.assertFalse(cancel.properties["all"]["default"])
        self.assertEqual(cancel.properties["all"]["type"], "boolean")

    def test_runtime_accepts_declared_fields_and_rejects_unknown_actions(self):
        scope = ToolScope("generate")
        validate_call("generate", {"prompt": "a tree", "count": 1}, self.specs, scope)
        for action, body in (
            ("nai_generate", {}),
            ("generate", {"prompt": "a tree", "operation": "generate"}),
        ):
            with self.subTest(action=action, body=body):
                with self.assertRaises(ValueError):
                    validate_call(action, body, self.specs, scope)
        validate_call("generate", {"prompt": "a tree", "steps": 18}, self.specs, scope)
        scope = prepare_scope(
            {"operation": "generate", "features": ["sampling"]}, self.specs, scope
        )
        self.assertEqual(scope.features, frozenset({"sampling"}))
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
                "prompt": "a tree", "vibe_refs": "all",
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
                    validate_call("generate", {"prompt": "a tree", **body}, self.specs, scope)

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
        self.assertNotIn("generate", project_spec(specs).properties["action"]["enum"])
        with self.assertRaises(ValueError):
            prepare_scope({"operation": "generate"}, specs, ToolScope())
        self.assertIn("status", project_spec(specs).properties["action"]["enum"])

    def test_field_guide_preserves_real_nested_contracts_and_constraints(self):
        source = self.source["generate"]
        scope = ToolScope("generate", frozenset(FEATURE_FIELDS))
        selected = operation_spec(source, scope)
        fields = {item["字段"]: item for item in field_guide(source, scope)}

        def without_notes(value):
            if isinstance(value, dict):
                return {key: without_notes(item) for key, item in value.items() if key != "description"}
            if isinstance(value, list):
                return [without_notes(item) for item in value]
            return value

        for name, rule in selected.properties.items():
            with self.subTest(field=name):
                expected = {key: value for key, value in rule.items() if key not in {"type", "enum", "description"}}
                self.assertEqual(without_notes(fields[name].get("规则", {})), without_notes(expected))
        characters = fields["characters"]["规则"]["items"]
        self.assertEqual(characters["required"], ["prompt"])
        center = characters["properties"]["center"]
        self.assertEqual(center["required"], ["x", "y"])
        self.assertEqual(center["properties"]["x"]["maximum"], 1)
        self.assertIn("V5", center["description"])
        references = fields["references"]["规则"]
        self.assertEqual(references["maxItems"], 16)
        image = references["items"]["properties"]["image"]
        self.assertIn("图库编号", image["description"])
        self.assertEqual(references["items"]["properties"]["image_index"]["minimum"], 1)
        self.assertLess(len(json.dumps(fields, ensure_ascii=False)), 12000)

    def test_the_visible_definition_is_one_small_fixed_block(self):
        """对外定义只有装载字段和 params：任何轮次、任何 scope 都是同一小块。"""
        spec = project_spec(self.specs)
        payload = {
            "name": spec.name,
            "description": spec.description,
            "properties": spec.properties,
        }
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        self.assertLess(len(encoded), 2000)
        self.assertIn("params", spec.properties)
        self.assertNotIn("prompt", spec.properties)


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

    async def test_plain_turns_get_the_same_fixed_tools_every_time(self):
        """普通聊天轮也挂同一份小定义：意图靠用户消息末尾的提示，不靠摘工具。"""
        access = self.plugin.plugin_cfg["access"]
        access["mode"] = "public"
        seen = []
        for user, model in (("alice", "nai4"), ("alice", "nai5"), ("alice", "nai4")):
            access["default_family"] = model
            batch = self.batch(user=user)
            request = LLMRequest(tool_set=ToolSet(self.plugin.tools(batch)))
            await self.plugin.ensure_tools(batch, request, TagSet())
            await self.plugin.inject(batch, request, TagSet())
            self.assertIn("nai", request.tool_set)
            seen.append(deepcopy(request.tool_set.get("nai").get_schema()))
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[1], seen[2])
        bob = LLMRequest(tool_set=ToolSet(self.plugin.tools(self.batch(user="bob"))))
        await self.plugin.inject(self.batch(user="bob"), bob, TagSet())
        self.assertIn("nai", bob.tool_set)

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
                self.assertIn("status", action["enum"])
                self.assertIn("generate", action["enum"])
        self.assertEqual(
            [record.getMessage() for record in captured.records],
            ["route=explicit model=nai4 tools=1", "route=reply model=nai4 tools=1"],
        )

    async def test_prepare_is_metadata_only_and_returns_the_field_guide(self):
        batch = self.batch(text="用 nai 看看")
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(batch, request, TagSet())
        tool = request.tool_set.get("nai")
        self.assertIn("generate", tool.parameters["properties"]["action"]["enum"])
        before_schema = json.dumps(tool.get_schema(), ensure_ascii=False, sort_keys=True)
        before = deepcopy(self.plugin.repo.state(self.plugin.owner(batch)))
        ready = json.loads(
            await tool.execute(batch, action="prepare", operation="generate", features=["director"])
        )
        self.assertEqual(ready["状态"], "已准备")
        fields = {item["字段"] for item in ready["字段"]}
        self.assertIn("references", fields)
        self.assertIn("说明", ready)
        self.assertIn("动作说明", ready)
        self.assertEqual(ready["动作说明"], prepare_scope_description("generate"))
        self.assertLess(len(ready["动作说明"]), 160)
        self.assertTrue(ready["动作说明"])
        self.assertEqual(self.plugin.repo.state(self.plugin.owner(batch)), before)
        self.assertEqual(self.plugin.repo.jobs(), [])
        await self.plugin.ensure_tools(batch, request, TagSet())
        schema = request.tool_set.get("nai").get_schema()
        self.assertEqual(json.dumps(schema, ensure_ascii=False, sort_keys=True), before_schema)
        self.assertNotIn("references", schema["parameters"]["properties"])
        self.plugin.client.generate.assert_not_awaited()

    async def test_same_object_cannot_replay_loading_into_another_user_or_turn(self):
        batch = self.batch()
        tool = self.plugin.tools(batch)[0]
        await tool.execute(batch, action="prepare", operation="generate", features=["sampling"])
        self.assertNotIn("generate", self.plugin.tools(batch)[0].scope.operations)
        self.assertNotIn("steps", self.plugin.tools(batch)[0].parameters["properties"])
        for fresh in (self.batch(user="bob"), self.batch(), self.batch(text="另一条消息")):
            with self.subTest(user=self.plugin.sender(fresh).user_id):
                self.assertIn(
                    "generate",
                    self.plugin.tools(fresh)[0].parameters["properties"]["action"]["enum"],
                )
                result = await tool.execute(fresh, action="generate", prompt="a tree")
                self.assertIn("本轮", result)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_reused_object_rechecks_current_permission_and_refreshes_on_rejection(self):
        batch = self.batch(text="用 NAI 画一张")
        tool = self.plugin.tools(batch)[0]
        self.assertNotIn("model", tool.parameters["properties"])
        self.plugin.plugin_cfg["access"]["allowlist"] = []
        result = await tool.execute(
            batch, action="generate", prompt="a tree", model="nai5", preview=True
        )
        dumped = json.dumps(result, ensure_ascii=False)
        self.assertTrue("模型不在可选范围" in dumped or "参数不对" in dumped, dumped)
        self.assertNotIn("已提交", dumped)
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_preview_only_defaults_to_preview_and_cannot_be_lowered(self):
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
        for value in (False, 0, "false", "0"):
            with self.subTest(value=value):
                result = await tool.execute(batch, action="generate", prompt="a tree", preview=value)
                self.assertIn("参数不对", json.dumps(result, ensure_ascii=False))
        self.assertEqual(len(seen), 1)
        for value in ():
            with self.subTest(value=value):
                result = await tool.execute(batch, action="generate", prompt="a tree", preview=value)
                self.assertIn("参数不对", json.dumps(result,ensure_ascii=False))
        self.assertEqual(len(seen), 1)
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

    async def test_params_channel_merges_object_and_flat_fields_win(self):
        """参数经 params 对象传入；同名字段平铺写的优先，坏 params 不进业务。"""
        seen = []

        async def fake_generate(event, **kwargs):
            seen.append(kwargs)
            return {"状态": "预览", "张数": 0}

        self.plugin.nai_generate = fake_generate
        batch = self.batch(text="用 NAI 画一只猫")
        tool = self.plugin.tools(batch)[0]
        result = await tool.execute(
            batch, action="generate", params={"prompt": "from params", "preview": True}
        )
        self.assertEqual(result["状态"], "预览")
        self.assertEqual(seen[-1]["prompt"], "from params")
        self.assertTrue(seen[-1]["preview"])
        result = await tool.execute(
            batch,
            action="generate",
            prompt="flat wins",
            params={"prompt": "from params", "preview": True},
        )
        self.assertEqual(result["状态"], "预览")
        self.assertEqual(seen[-1]["prompt"], "flat wins")
        for bad_params in ("not json", "[1, 2]"):
            bad = await tool.execute(batch, action="generate", params=bad_params)
            self.assertIn("params 要是对象", json.dumps(bad, ensure_ascii=False))
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_params_channel_obeys_default_named_and_recalled_models(self):
        seen = []

        async def fake_generate(event, **kwargs):
            seen.append(kwargs)
            return {"状态": "预览", "张数": 0}

        self.plugin.nai_generate = fake_generate
        self.plugin.plugin_cfg["access"]["default_family"] = "nai4"
        cases = (
            ("用 NAI 画一只猫", {"model": "nai5"}, "nai4"),
            ("用 nai5 画一只猫", {"model": "nai4"}, "nai5"),
            ("用 NAI 再画一张", {"model": "nai5", "recall": True}, "nai5"),
            ("用 NAI 再画一张", {"model": "nai5", "inherit": True}, "nai5"),
        )
        for text, fields, expected in cases:
            with self.subTest(text=text, fields=fields):
                batch = self.batch(text=text)
                tool = self.plugin.tools(batch)[0]
                schema_before = json.dumps(tool.get_schema(), sort_keys=True)
                result = await tool.execute(
                    batch, action="generate", params={"prompt": "a cat", "preview": True, **fields}
                )
                self.assertEqual(result["状态"], "预览", result)
                self.assertEqual(seen[-1]["model"], expected)
                self.assertEqual(json.dumps(tool.get_schema(), sort_keys=True), schema_before)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_false_recall_and_inherit_cannot_bypass_model_defaults(self):
        seen = []

        async def fake_generate(event, **kwargs):
            seen.append(kwargs)
            return {"状态": "预览", "张数": 0}

        self.plugin.nai_generate = fake_generate
        self.plugin.plugin_cfg["access"]["default_family"] = "nai4"
        for channel in ("flat", "params"):
            for flag in ("recall", "inherit"):
                for value in (False, "false", "0", "否", 0):
                    with self.subTest(channel=channel, flag=flag, value=value):
                        batch = self.batch(text="用 NAI 画一只猫")
                        body = {"prompt": "a cat", "model": "nai5", "preview": True, flag: value}
                        fields = {"params": body} if channel == "params" else body
                        result = await self.plugin.tools(batch)[0].execute(
                            batch, action="generate", **fields
                        )
                        self.assertEqual(result["状态"], "预览", result)
                        self.assertIs(seen[-1][flag], False)
                        self.assertEqual(seen[-1]["model"], "nai4")
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_invalid_recall_and_inherit_report_field_types_before_business(self):
        run = AsyncMock(side_effect=AssertionError("非法布尔值不应进入业务"))
        self.plugin.nai_generate = run
        for channel in ("flat", "params"):
            for flag in ("recall", "inherit"):
                for value in ("banana", 2):
                    with self.subTest(channel=channel, flag=flag, value=value):
                        batch = self.batch(text="用 NAI 画一张，只预览")
                        body = {"prompt": "a cat", "preview": True, flag: value}
                        fields = {"params": body} if channel == "params" else body
                        reply = await self.plugin.tools(batch)[0].execute(batch, action="generate", **fields)
                        self.assertEqual(reply["状态"], "参数不对", reply)
                        self.assertIn(flag, json.dumps(reply, ensure_ascii=False))
        run.assert_not_awaited()
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_params_channel_cannot_bypass_permission_or_inject_identity(self):
        batch = self.batch(text="用 NAI 画一只猫")
        self.plugin.plugin_cfg["access"]["allowlist"] = []
        for params in (
            {"prompt": "a cat", "model": "nai5", "preview": True},
            {"prompt": "a cat", "owner": "bob"},
            json.dumps({"prompt": "a cat", "inputs": {"sid": "another-chat"}}),
        ):
            with self.subTest(params=params):
                result = await self.plugin.tools(batch)[0].execute(batch, action="generate", params=params)
                self.assertIn("参数不对", json.dumps(result, ensure_ascii=False))
                self.assertNotIn("已提交", json.dumps(result, ensure_ascii=False))
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def offline_loop(self, batch, tool=None, request=None, mutate_tools=None):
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
        prompt_snapshots = []

        class OfflineModel:
            model = SimpleNamespace(provider_name="offline-fixture", model_name="scope-loop")

            async def chat(self, request):
                snapshots.append(deepcopy(request.tools))
                prompt_snapshots.append([deepcopy(message.to_dict()) for message in request.messages])
                if len(snapshots) == 1 and mutate_tools is not None:
                    mutate_tools(request.tool_set)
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

        supplied_request = request is not None
        request = request if supplied_request else LLMRequest(tool_set=ToolSet([tool] if tool else []))
        if tool is None:
            if not supplied_request:
                await self.plugin.inject(batch, request, TagSet())
            messages = deepcopy(request.messages) if supplied_request else [OpenAIMessage(role="user", content="请画一棵树")]
            context = AgentExecutionContext(event=batch, messages=messages)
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
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(snapshots[1], snapshots[2])
        for current in prompt_snapshots[1:]:
            self.assertEqual(current[:len(prompt_snapshots[0])], prompt_snapshots[0])
        first = snapshots[0][0]["function"]["parameters"]["properties"]
        second = snapshots[1][0]["function"]["parameters"]["properties"]
        self.assertNotIn("steps", first)
        self.assertEqual(first, second)
        self.assertIn("params", first)
        self.assertIn("generate", first["action"]["enum"])
        self.assertEqual(
            json.loads(results[0].llm_response.tool_results[0]["content"])["状态"], "已准备"
        )
        preview = json.loads(results[1].llm_response.tool_results[0]["content"])
        self.assertEqual(preview["状态"], "预览", preview)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
        return snapshots

    async def native_host_request(self, batch, other_tools, late_hook=None):
        """实际运行 Kira BuildRequest 和 AssembleRequest；仅宿主服务用离线桩。"""
        values = {"locale.lang": "zh-CN", "bot_config.agent.max_tool_loop": 4,
                  "bot_config.agent.max_tool_calls_per_turn": 4}
        host_config = SimpleNamespace(
            get=lambda key, default=None: {},
            get_config=lambda key, default=None: values.get(key, default),
            get_timezone=lambda: None,
        )
        persona = SimpleNamespace(id="fixture-persona", content="合成测试人设", chat_rules="只陈述已知事实",
                                  private_chat_rules="", group_chat_rules="")
        prompt_manager = PromptManager(host_config, SimpleNamespace(get_persona=AsyncMock(return_value=persona)))
        history = [{"role": "user", "content": "共同历史"}, {"role": "assistant", "content": "保留原记录"}]
        stored = SimpleNamespace(session_title="缓存测试", flatten_content=lambda: deepcopy(history))
        legacy = StudioTool(self.plugin, "nai", "宿主注册的旧短入口", {}, ())
        services = SimpleNamespace(
            config=host_config,
            session_manager=SimpleNamespace(get_session=AsyncMock(return_value=stored)),
            prompt_manager=prompt_manager,
            provider_mgr=SimpleNamespace(get_default_llm=lambda **kwargs: SimpleNamespace()),
            tool_manager=SimpleNamespace(build_tool_set=lambda: ToolSet([*other_tools, legacy])),
            mcp_manager=SimpleNamespace(get_tool_server_map=lambda: {}),
            skills_manager=SimpleNamespace(skills_info=[]),
            subagent_manager=SimpleNamespace(presets=SimpleNamespace(build_presets_prompt=lambda sid: None)),
            message_history=None,
        )
        # 仅替代前置消息格式化；Build 与 Assemble 仍运行真实宿主实现。
        for message in batch.messages:
            if message.message_str is None:
                message.message_str = "".join(element.text for element in message.chain if isinstance(element, fixtures.Text))
        native = IMBatchContext(services=services, event=batch)
        self.assertTrue(await BuildRequestStage().run(native))

        async def plugin_hooks(event, request, tags):
            await self.plugin.inject(event, request, tags)
            await self.plugin.ensure_tools(event, request, tags)

        handlers = [SimpleNamespace(exec_handler=plugin_hooks)]
        if late_hook is not None:
            handlers.append(SimpleNamespace(exec_handler=late_hook))
        with patch("core.workflow.src.im.stages.assemble.event_handler_reg.get_handlers", return_value=handlers):
            self.assertTrue(await AssembleRequestStage().run(native))
        self.assertEqual(native.request.tools, native.request.tool_set.to_list())
        persisted = "".join(item.to_string() for item in native.request.user_prompt if item.persist)
        self.assertEqual(native.new_messages[0].content, persisted)
        for item in native.request.user_prompt:
            if item.name in {"nai_studio_turn", "nai_studio_completion"}:
                self.assertFalse(item.persist)
                self.assertNotIn(item.to_string(), persisted)
        return native.request

    def foreign_tools(self):
        return [StudioTool(self.plugin, name, "固定外部工具", {"value": {"type": "string"}}, ())
                for name in ("fixture_first", "fixture_second")]

    async def test_native_pipeline_preserves_tools_and_system_across_plain_named_and_notice_turns(self):
        foreign = self.foreign_tools()
        plain = await self.native_host_request(self.batch("正常聊天，不要出图"), foreign)
        named_batch = self.batch("用 NAI 画一棵树，只预览")
        named = await self.native_host_request(named_batch, foreign)
        self.assertEqual(plain.tools, named.tools)
        self.assertEqual([item.to_dict() for item in plain.messages[:-1]],
                         [item.to_dict() for item in named.messages[:-1]])
        hints = [item for item in named.user_prompt if item.name == "nai_studio_turn"]
        self.assertEqual(len(hints), 1)
        self.assertFalse(hints[0].persist)
        await self.offline_loop(named_batch, request=named)
        notice_batch = self.batch("")
        notice_batch.messages[-1].extra = {"nai_studio_completion": True, "nai_studio_facts": "第 1 张画好了"}
        notice = await self.native_host_request(notice_batch, list(reversed(foreign)))
        self.assertEqual(named.tools, notice.tools)
        self.assertEqual([item.to_dict() for item in named.messages[:-1]],
                         [item.to_dict() for item in notice.messages[:-1]])
        self.assertFalse(next(item for item in notice.user_prompt if item.name == "nai_studio_completion").persist)
        refused = await notice.tool_set.get("nai").execute(notice_batch, action="generate", params={"prompt": "a tree"})
        self.assertIn("这轮不调用", json.dumps(refused, ensure_ascii=False))
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_native_agent_keeps_schema_snapshot_when_tool_set_changes(self):
        foreign = self.foreign_tools()
        batch = self.batch("用 NAI 画一棵树，只预览")
        request = await self.native_host_request(batch, foreign)
        mutated = []

        def mutate_tools(tools):
            tools.add(foreign[0])
            mutated.append([item.name for item in tools.tools])

        snapshots = await self.offline_loop(batch, request=request, mutate_tools=mutate_tools)
        self.assertEqual(mutated, [["nai", "fixture_second", "fixture_first"]])
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(snapshots[1], snapshots[2])

    async def test_native_assemble_does_not_hide_a_later_plugins_tool_reordering(self):
        foreign = self.foreign_tools()
        before = await self.native_host_request(self.batch("用 NAI 看看"), foreign)

        async def late_hook(event, request, tags):
            request.tool_set.add(foreign[0])

        after = await self.native_host_request(self.batch("用 NAI 看看"), foreign, late_hook=late_hook)
        self.assertEqual([item["function"]["name"] for item in before.tools],
                         ["nai", "fixture_first", "fixture_second"])
        self.assertEqual([item["function"]["name"] for item in after.tools],
                         ["nai", "fixture_second", "fixture_first"])
        self.assertEqual(before.tools[0], after.tools[0])
        self.assertEqual(before.messages[0].to_dict(), after.messages[0].to_dict())

    async def test_native_kira_root_loop_loads_then_uses_schema_without_reinjecting(self):
        snapshots = await self.offline_loop(self.batch(text="用 nai 看看"))
        self.assertIn(
            "generate",
            snapshots[0][0]["function"]["parameters"]["properties"]["action"]["enum"],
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
        before = json.dumps(schema, ensure_ascii=False, sort_keys=True)
        other = self.plugin.tools(self.batch(user="bob"))[0].get_schema()
        await tool.execute(batch, action="prepare", operation="generate", features=["director"])
        self.assertIs(schema, tool.get_schema())
        self.assertEqual(json.dumps(schema, ensure_ascii=False, sort_keys=True), before)
        self.assertNotIn("references", schema["parameters"]["properties"])
        self.assertNotIn("references", other["parameters"]["properties"])

    async def test_final_result_releases_prepared_scope(self):
        batch = self.batch()
        await self.plugin.tools(batch)[0].execute(batch, action="prepare", operation="generate")
        self.assertNotIn("generate", self.plugin.tools(batch)[0].scope.operations)
        await self.plugin.clear_tool_scope(batch, "done")
        self.assertNotIn("generate", self.plugin.tools(batch)[0].scope.operations)
        self.assertIn(
            "generate", self.plugin.tools(batch)[0].parameters["properties"]["action"]["enum"]
        )
