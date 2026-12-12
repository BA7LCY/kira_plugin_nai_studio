"""精确参考字段：references 是唯一字段名，旧名 director 不再接受。

插件不写聊天句子，写错字段时只回结构化事实：原因码、多余字段、允许字段和
相关输入，让模型能自己改对，而不是猜一句话安抚用户。
"""

import json
import tempfile
import unittest

import test_studio as fixtures
from kira_plugin_nai_studio.core.request_application import RequestFieldError, request_snapshot
from kira_plugin_nai_studio.main import NaiStudio, StudioTool

REFERENCE_FIELDS = ["description", "strength", "info", "kind", "prefer_same_outfit", "fidelity"]


class SnapshotFieldFactsTests(unittest.TestCase):
    def test_an_unknown_reference_key_lists_the_allowed_six(self):
        with self.assertRaises(RequestFieldError) as caught:
            request_snapshot({
                "model": "nai4",
                "prompt": "a tree",
                "director": [{"strength": 0.5, "picture": "x"}],
            })
        self.assertEqual(
            caught.exception.facts,
            {
                "原因码": "unknown_field",
                "字段": ["picture"],
                "允许": REFERENCE_FIELDS,
                "相关输入": "inputs.director",
            },
        )
        self.assertIsInstance(caught.exception, ValueError)


class ReferenceFieldTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.event = fixtures.event(user="alice", text="用 nai 画一棵树，带精确参考")
        self.ctx.sessions[self.event.sid] = self.event.session
        prepared = await self.plugin.run_registered_tool(
            "nai", self.event, action="prepare", operation="generate", features=["director"]
        )
        self.assertEqual(prepared["状态"], "已准备")
        self.assertIn("references", [item["字段"] for item in prepared["字段"]])

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def call(self, **kwargs):
        return await self.plugin.run_registered_tool("nai", self.event, action="generate", **kwargs)

    async def test_the_new_name_reaches_the_handler(self):
        result = await self.call(prompt="a tree", references=[{"image_index": 1}])
        self.assertEqual(result["状态"], "参数不对")
        self.assertEqual(result["说明"], "精确参考需要附图")

    async def test_the_old_name_is_rejected_as_an_unknown_field(self):
        # 旧名不再折叠成 references：单独给、和 references 一起给，都按未知字段拒绝。
        for extra in ({"director": [{"image_index": 1}]},
                      {"director": [{"image_index": 1}], "references": [{"image_index": 1}]}):
            result = await self.call(prompt="a tree", **extra)
            self.assertEqual(result["状态"], "参数不对", result)
            self.assertIn("director", json.dumps(result, ensure_ascii=False), result)


class SnapshotErrorReplyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.event = fixtures.event(user="alice", text="保存一个方案")
        self.ctx.sessions[self.event.sid] = self.event.session
        live = self.plugin.tools(self.event)[0]
        spec = live.parts["recipes"]
        # parts 里是 ToolSpec，真正派发的是 StudioTool；直接构造它才能覆盖异常映射。
        self.action = StudioTool(self.plugin, spec.name, spec.description, spec.properties, spec.required)

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def test_a_bad_snapshot_answers_with_fields_not_a_sentence(self):
        reply = await self.action.execute(
            self.event,
            recipe_action="save",
            name="测试方案",
            request={
                "model": "nai4",
                "prompt": "a tree",
                "director": [{"strength": 0.5, "picture": "x"}],
            },
        )
        result = json.loads(reply)
        self.assertEqual(result["状态"], "参数不对")
        self.assertEqual(result["原因码"], "unknown_field")
        self.assertEqual(result["字段"], ["picture"])
        self.assertEqual(result["允许"], REFERENCE_FIELDS)
        self.assertEqual(result["相关输入"], "inputs.director")
        self.assertEqual(result["动作"], "recipes")
