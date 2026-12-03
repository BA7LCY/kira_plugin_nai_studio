"""状态里的余额与延迟：默认不联网，点名查时才去问接口，查不到就说查不到。"""

import json
import tempfile
import unittest
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.core import diagnostics
from kira_plugin_nai_studio.main import NaiStudio, StudioTool


class StatusProbeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        cfg = fixtures.defaults()
        cfg["nai4"]["size"] = "512x512"
        self.plugin = NaiStudio(self.ctx, cfg)
        await self.plugin.initialize()
        self.plugin.client.subscription = AsyncMock(
            return_value={"provider": "primary", "fixed": 30, "purchased": 5}
        )
        self.plugin.client.probe_detail = AsyncMock(
            return_value=[("primary", 120), ("backup", 340)]
        )

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def status(self, **kwargs):
        return await StudioTool(self.plugin, "nai_status", "", {}).execute(
            fixtures.event(), **kwargs
        )

    async def test_plain_status_does_not_probe_the_interfaces(self):
        payload = json.loads(await self.status())
        self.assertNotIn("余额", payload)
        self.assertNotIn("延迟", payload)
        self.plugin.client.subscription.assert_not_awaited()
        self.plugin.client.probe_detail.assert_not_awaited()

    async def test_probe_reports_the_balance_and_the_fastest_interfaces(self):
        payload = json.loads(await self.status(probe=True))
        self.assertEqual(payload["余额"], "剩余 35 张（订阅 30 + 购买 5）")
        self.assertEqual(payload["延迟"], "接口延迟：primary 120ms、backup 340ms")
        # 队列和上次参数照旧，查询余额没有挤掉原来的内容。
        self.assertIn("排队", payload)
        self.assertIn("预计秒", payload)
        self.plugin.client.subscription.assert_awaited_once()
        self.plugin.client.probe_detail.assert_awaited_once()

    async def test_two_probes_in_a_row_reuse_the_measurement(self):
        await self.status(probe=True)
        await self.status(probe=True)
        self.plugin.client.subscription.assert_awaited_once()
        self.plugin.client.probe_detail.assert_awaited_once()

    async def test_changing_the_connections_measures_again(self):
        await self.status(probe=True)
        self.plugin.client.config["connections"] = "[]"
        await self.status(probe=True)
        self.assertEqual(self.plugin.client.subscription.await_count, 2)

    async def test_an_interface_without_balance_says_where_to_look(self):
        self.plugin.client.subscription = AsyncMock(return_value=None)
        self.plugin.client.probe_detail = AsyncMock(return_value=[])
        payload = json.loads(await self.status(probe=True))
        self.assertEqual(payload["余额"], diagnostics.NO_BALANCE)
        self.assertEqual(payload["延迟"], diagnostics.NO_LATENCY)

    async def test_a_broken_lookup_never_breaks_the_status_answer(self):
        self.plugin.client.subscription = AsyncMock(side_effect=RuntimeError("boom"))
        payload = json.loads(await self.status(probe=True))
        self.assertEqual(payload["余额"], diagnostics.NO_BALANCE)
        self.assertEqual(payload["延迟"], diagnostics.NO_LATENCY)
        self.assertIn("排队", payload)

    async def test_the_probe_switch_has_to_be_a_boolean(self):
        payload = json.loads(await self.status(probe="yes"))
        self.assertEqual(payload["状态"], "参数不对")
        self.assertIn("布尔值", payload["说明"])
        self.plugin.client.subscription.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
