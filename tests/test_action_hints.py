"""动作或字段用错时只回原因码和可用线索（T4-c）。

低能力模型常写错动作名、忘了先 prepare 或填错字段，过去只能读一整句中文再猜。
这里守住四类错误的结构化事实、「可用替代」推断，以及常驻入口那行把常见说法
对应到动作的数据；回包不再带指路句子。
"""

import tempfile
import unittest

import test_studio as fixtures
from kira_plugin_nai_studio.core.tool_catalog import tool_specs
from kira_plugin_nai_studio.core.tool_discovery import (
    ENTRY_DESCRIPTION,
    CallProblem,
    ToolScope,
    alternative_actions,
    prepare_scope,
    validate_call,
)
from kira_plugin_nai_studio.main import NaiStudio


def catalog():
    return tool_specs(
        enabled=True,
        allowlisted=True,
        batch=4,
        automatic=False,
        models=("nai4", "nai4c", "nai5", "nai5c", "nai5m"),
    )


class CallProblemFactsTests(unittest.TestCase):
    """四类用错方式只给事实，不写「请改成……」的句子。"""

    def setUp(self):
        self.specs = catalog()

    def test_an_unknown_action_reports_itself(self):
        with self.assertRaises(CallProblem) as caught:
            validate_call("nai_generate", {}, self.specs, ToolScope())
        self.assertEqual(
            caught.exception.facts,
            {"原因码": "unknown_action", "动作": "nai_generate"},
        )
        self.assertIsInstance(caught.exception, ValueError)

    def test_an_unprepared_action_lists_what_is_loaded(self):
        scope = prepare_scope({"operation": "inspect"}, self.specs, ToolScope())
        with self.assertRaises(CallProblem) as caught:
            validate_call("generate", {"prompt": "a tree"}, self.specs, scope)
        self.assertEqual(
            caught.exception.facts,
            {"原因码": "not_prepared", "动作": "generate", "已加载": ["inspect"]},
        )

    def test_an_unknown_field_lists_the_field_names(self):
        scope = prepare_scope({"operation": "generate"}, self.specs, ToolScope())
        with self.assertRaises(CallProblem) as caught:
            validate_call(
                "generate", {"prompt": "a tree", "colour": "red"}, self.specs, scope
            )
        self.assertEqual(
            caught.exception.facts,
            {"原因码": "unknown_field", "字段": ["colour"]},
        )

    def test_a_missing_field_lists_the_field_names(self):
        scope = prepare_scope({"operation": "select"}, self.specs, ToolScope())
        with self.assertRaises(CallProblem) as caught:
            validate_call("select", {}, self.specs, scope)
        self.assertEqual(caught.exception.facts["原因码"], "missing_field")
        self.assertEqual(sorted(caught.exception.facts["字段"]), ["model", "preset"])


class AlternativeActionTests(unittest.TestCase):
    """能推断出的替代动作最多三个，且不把写错的名字塞回去。"""

    def setUp(self):
        self.specs = catalog()

    def test_a_misnamed_action_points_at_the_real_one(self):
        hints = alternative_actions(
            "nai_generate", {"prompt": "a cat"}, self.specs, "用 nai 画一只猫"
        )
        self.assertIn("generate", hints)
        self.assertNotIn("nai_generate", hints)
        self.assertLessEqual(len(hints), 3)

    def test_hints_stop_at_three(self):
        hints = alternative_actions("x", {"prompt": "a tree"}, self.specs)
        self.assertEqual(len(hints), 3, hints)

    def test_no_hint_when_nothing_matches(self):
        self.assertEqual(alternative_actions("status", {}, self.specs, ""), [])


class EntryMappingTests(unittest.TestCase):
    """常驻入口只多一行数据，说明常见说法对应哪个动作。"""

    def test_the_entry_line_maps_common_words_to_actions(self):
        self.assertIn("常见说法对应动作", ENTRY_DESCRIPTION)
        for piece in (
            "模糊查词 tags",
            "查参数 inspect",
            "放大 upscale",
            "处理现成图 augment",
        ):
            self.assertIn(piece, ENTRY_DESCRIPTION)
        self.assertNotIn("请先", ENTRY_DESCRIPTION)
        self.assertNotIn("请改", ENTRY_DESCRIPTION)


class ErrorReplyTests(unittest.IsolatedAsyncioTestCase):
    """走到工具入口也保持结构化：状态、原因码、替代动作，没有中文长句。"""

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        config["access"]["extra_image_tools"] = True
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.event = fixtures.event(user="alice", text="用 nai 画一棵树")
        self.ctx.sessions[self.event.sid] = self.event.session

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def call(self, **kwargs):
        return await self.plugin.run_registered_tool("nai", self.event, **kwargs)

    async def test_a_misnamed_action_answers_with_a_reason_code(self):
        result = await self.call(action="nai_generate", prompt="a tree")
        self.assertEqual(result["状态"], "参数不对", result)
        self.assertEqual(result["原因码"], "unknown_action", result)
        self.assertEqual(result["动作"], "nai_generate", result)
        self.assertIn("generate", result["可用替代"], result)
        self.assertNotIn("说明", result)
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_missing_fields_answer_with_the_field_names(self):
        result = await self.call(action="select")
        self.assertEqual(result["状态"], "参数不对", result)
        self.assertEqual(result["原因码"], "missing_field", result)
        self.assertEqual(sorted(result["字段"]), ["model", "preset"], result)
        self.assertNotIn("说明", result)
        self.assertEqual(self.plugin.repo.jobs(), [])
