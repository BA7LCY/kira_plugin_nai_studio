"""参数类型按 schema 归一，并把改过与改不了的事实交给模型（T3-c）。

模型常把 true、18、4.5 写成字符串。插件在同一次调用里改成本来类型并回「已修正」；
改不了的保留原校验，但错误里带「期望」「实际」两个字段，模型能自己改一次。
"""

import tempfile
import unittest

import test_studio as fixtures
from kira_plugin_nai_studio.main import NaiStudio


class TypeNormalizationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.event = fixtures.event(user="alice", text="用 nai 画一棵树")
        self.ctx.sessions[self.event.sid] = self.event.session

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def prepare(self, **kwargs):
        return await self.plugin.run_registered_tool(
            "nai", self.event, action="prepare", **kwargs
        )

    async def call(self, **kwargs):
        return await self.plugin.run_registered_tool("nai", self.event, **kwargs)

    async def test_a_text_true_turns_into_a_real_boolean(self):
        await self.prepare(operation="generate")
        result = await self.call(action="generate", prompt="a tree", preview="true")
        self.assertEqual(result["状态"], "预览", result)
        self.assertEqual(
            result["已修正"], [{"字段": "preview", "原值": "true", "改为": True}]
        )

    async def test_text_numbers_turn_into_integers_and_floats(self):
        await self.prepare(operation="generate", features=["sampling"])
        result = await self.call(
            action="generate",
            prompt="a tree",
            steps="18",
            scale="4.5",
            preview=True,
        )
        self.assertEqual(result["状态"], "预览", result)
        self.assertEqual(result["步数"], 18)
        self.assertAlmostEqual(result["缩放"], 4.5)
        self.assertIn(
            {"字段": "steps", "原值": "18", "改为": 18}, result["已修正"]
        )
        self.assertIn(
            {"字段": "scale", "原值": "4.5", "改为": 4.5}, result["已修正"]
        )

    async def test_a_float_with_no_fraction_turns_into_an_integer(self):
        await self.prepare(operation="generate", features=["sampling"])
        result = await self.call(
            action="generate", prompt="a tree", steps=18.0, preview=True
        )
        self.assertEqual(result["状态"], "预览", result)
        self.assertEqual(result["步数"], 18)
        self.assertEqual(result["已修正"], [{"字段": "steps", "原值": 18.0, "改为": 18}])

    async def test_already_correct_types_stay_untouched(self):
        await self.prepare(operation="generate", features=["sampling"])
        result = await self.call(
            action="generate", prompt="a tree", steps=18, preview=True
        )
        self.assertEqual(result["状态"], "预览", result)
        self.assertNotIn("已修正", result)

    async def test_an_unconvertible_value_reports_expected_and_actual(self):
        await self.prepare(operation="generate", features=["sampling"])
        result = await self.call(
            action="generate", prompt="a tree", steps="many", preview=True
        )
        self.assertEqual(
            result,
            {
                "状态": "参数不对",
                "原因码": "wrong_type",
                "字段": "steps",
                "期望": "整数",
                "实际": "文字",
            },
        )
