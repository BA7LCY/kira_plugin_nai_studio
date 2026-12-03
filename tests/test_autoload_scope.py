"""直接点名未加载的动作或参数组时，同一请求内先补加载（T3-b）。

低能力模型常省略 prepare 直接调用，过去会卡在「这个动作还没加载」上多走一轮。
这里守住：直接点名动作能出预览、点名参数组能补组、权限/预览/校验仍按原顺序，
并且补过加载的回包带「已自动加载」标记。
"""

import tempfile
import unittest

import test_studio as fixtures
from kira_plugin_nai_studio.main import NaiStudio


class AutoloadScopeTests(unittest.IsolatedAsyncioTestCase):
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

    async def prepare(self, event=None, **kwargs):
        return await self.plugin.run_registered_tool(
            "nai", event or self.event, action="prepare", **kwargs
        )

    async def call(self, event=None, **kwargs):
        return await self.plugin.run_registered_tool("nai", event or self.event, **kwargs)

    async def test_a_direct_generate_without_prepare_reaches_the_preview(self):
        # 没 prepare 也不该被「还没加载」挡住：照样给出预览事实。
        result = await self.call(action="generate", prompt="a tree", preview=True)
        self.assertEqual(result["状态"], "预览", result)
        self.assertNotIn("说明", result)

    async def test_naming_another_operation_auto_loads_generate(self):
        # 换一段只指向 inspect 的话，作用域里就只有 inspect；再点名 generate 才需要补。
        event = fixtures.event(user="alice", text="用 nai 看看这张图的参数")
        self.ctx.sessions[event.sid] = event.session
        prepared = await self.prepare(event, operation="inspect")
        self.assertEqual(prepared["状态"], "已准备", prepared)
        result = await self.call(event, action="generate", prompt="a tree", preview=True)
        self.assertEqual(result["状态"], "预览", result)
        self.assertIs(result.get("已自动加载"), True, result)

    async def test_a_named_field_group_is_loaded_for_the_same_call(self):
        # 只加载 generate 不带参数组，随后给 seed 时应在同一次调用里补上 sampling。
        prepared = await self.prepare(operation="generate")
        self.assertEqual(prepared["参数组"], [], prepared)
        result = await self.call(
            action="generate", prompt="a tree", seed=123, preview=True
        )
        self.assertEqual(result["状态"], "预览", result)
        self.assertEqual(result.get("种子"), 123, result)
        self.assertIs(result.get("已自动加载"), True, result)

    async def test_references_auto_load_the_director_group(self):
        # 直接给 references 也要能触发补加载，并落到「需要附图」这一步而不是「尚未加载」。
        await self.prepare(operation="generate")
        result = await self.call(
            action="generate",
            prompt="a tree",
            references=[{"image_index": 1}],
            preview=True,
        )
        self.assertEqual(result["状态"], "参数不对", result)
        self.assertEqual(result["说明"], "精确参考需要附图", result)

    async def test_prepare_stops_after_four_operations(self):
        # 一次准备最多四个动作；第五个如实回原因码和已加载清单，不静默丢掉。
        event = fixtures.event(user="alice", text="工具准备上限")
        self.ctx.sessions[event.sid] = event.session
        for name in ("inspect", "presets", "tags", "status"):
            prepared = await self.prepare(event, operation=name)
            self.assertEqual(prepared["状态"], "已准备", (name, prepared))
        refused = await self.prepare(event, operation="tasks")
        self.assertEqual(refused["状态"], "拒绝", refused)
        self.assertEqual(refused["原因码"], "too_many_prepared", refused)
        self.assertEqual(len(refused["已加载"]), 4, refused)
