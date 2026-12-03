"""AI 超分关着时的拦截（T2-c）。

关掉 AI 超分只是不能用它，不代表可以拿远端普通放大顶上：这条消息点名要 AI 超分，
插件就回一条事实——没执行，或者拒绝顶替，不产生新图，也不替模型写一句话。
"""

import tempfile
import unittest
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.main import NaiStudio


class AiUpscaleRefusalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        config["ai_upscale"]["enabled"] = False
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.plugin.client.upscale = AsyncMock()

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def event(self, text):
        event = fixtures.event(user="alice", text=text)
        self.ctx.sessions[event.sid] = event.session
        return event

    async def call(self, event, action, **kwargs):
        return await self.plugin.run_registered_tool("nai", event, action=action, **kwargs)

    async def prepare(self, event, operation):
        return await self.call(event, "prepare", operation=operation)

    def assert_nothing_happened(self):
        self.plugin.client.upscale.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_ai_upscale_when_off_reports_not_executed(self):
        event = self.event("用 AI 超分这张图 2 倍")
        result = await self.call(event, "ai_upscale")
        self.assertEqual(
            result, {"状态": "未执行", "原因码": "ai_upscale_off", "动作": "ai_upscale"}
        )
        self.assert_nothing_happened()

    async def test_remote_upscale_is_refused_when_ai_upscale_was_asked(self):
        event = self.event("用 AI 超分这张图 2 倍")
        prepared = await self.prepare(event, "upscale")
        self.assertEqual(prepared["状态"], "已准备")
        result = await self.call(event, "upscale")
        self.assertEqual(
            result, {"状态": "拒绝", "原因码": "ai_upscale_substitute", "动作": "upscale"}
        )
        self.assert_nothing_happened()

    async def test_local_upscale_is_not_mistaken_for_a_substitute(self):
        event = self.event("用 AI 超分这张图 2 倍")
        await self.prepare(event, "upscale")
        result = await self.call(event, "upscale", local=True)
        # 本机放大不联网；它走到「还没有发过的批次」说明拦截没有误伤它。
        self.assertEqual(result["状态"], "参数不对")
        self.assertIn("还没有发过的批次", result["说明"])
        self.assertNotEqual(result.get("原因码"), "ai_upscale_substitute")
        self.plugin.client.upscale.assert_not_awaited()

    async def test_plain_upscale_without_ai_wording_is_not_refused(self):
        event = self.event("把这张图放大两倍")
        await self.prepare(event, "upscale")
        result = await self.call(event, "upscale")
        self.assertEqual(result["状态"], "参数不对")
        self.assertIn("还没有发过的批次", result["说明"])
        self.assertNotEqual(result.get("原因码"), "ai_upscale_substitute")
        self.plugin.client.upscale.assert_not_awaited()

    async def test_enabling_ai_upscale_lifts_the_refusal(self):
        self.plugin.plugin_cfg["ai_upscale"]["enabled"] = True
        event = self.event("用 AI 超分这张图 2 倍")
        result = await self.call(event, "ai_upscale")
        self.assertNotEqual(result.get("原因码"), "ai_upscale_off")
        self.plugin.client.upscale.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
