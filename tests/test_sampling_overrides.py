import asyncio
import json
import tempfile
import unittest
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.core.tool_catalog import tool_specs
from kira_plugin_nai_studio.main import NaiStudio, StudioTool


class OverrideTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        cfg = fixtures.defaults()
        cfg["nai4"]["size"] = "512x512"
        cfg["queue"]["batch"] = 4
        self.plugin = NaiStudio(self.ctx, cfg)
        await self.plugin.initialize()
        self.plugin.client.generate = AsyncMock(return_value=(fixtures.PNG, "primary", None, 7))
        self.plugin.repo.save_presets(
            0, {"presets": [fixtures.preset()], "defaults": {"nai4": "guaji_nai4"}}
        )

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def finish(self):
        while self.plugin.worker.tasks:
            await asyncio.gather(*list(self.plugin.worker.tasks.values()))

    async def generate(self, **kwargs):
        return await StudioTool(self.plugin, "nai_generate", "", {}).execute(
            fixtures.event(), prompt="a tree", **kwargs
        )

    async def refusal(self, **kwargs):
        text = await self.generate(**kwargs)
        self.assertIsNone(
            self.plugin.client.generate.await_args,
            "参数被拒时不应该真的去画",
        )
        payload = json.loads(text)
        self.assertEqual(payload["状态"], "参数不对")
        return payload["说明"]

    async def test_one_off_sampling_reaches_the_request(self):
        await self.generate(
            sampler="k_dpmpp_2m",
            noise_schedule="exponential",
            cfg_rescale=0.3,
            uc_preset="light",
            variety_plus=True,
        )
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(request.sampler, "k_dpmpp_2m")
        self.assertEqual(request.noise_schedule, "exponential")
        self.assertEqual(request.cfg_rescale, 0.3)
        self.assertEqual(request.uc_preset, "light")
        self.assertTrue(request.variety_plus)

    async def test_unknown_algorithm_names_what_the_model_takes(self):
        message = await self.refusal(sampler="ddim")
        self.assertIn("这个模型没有 ddim 这个生成算法", message)
        self.assertIn("k_euler_ancestral", message)

    async def test_unsupported_detail_method_is_refused(self):
        message = await self.refusal(noise_schedule="native")
        self.assertIn("细节生成方式只有", message)

    async def test_variety_plus_must_be_a_switch(self):
        message = await self.refusal(variety_plus="yes")
        self.assertIn("布尔值", message)

    async def test_cfg_rescale_keeps_the_supported_range(self):
        message = await self.refusal(cfg_rescale=-1)
        self.assertIn("强度修正", message)

    async def test_recipe_generation_refuses_one_off_sampling(self):
        message = await self.refusal(recipe="guaji_nai4", sampler="k_euler")
        self.assertIn("方案生成不能混入", message)


class SchemaTests(unittest.TestCase):
    def test_tool_schema_lists_every_override(self):
        specs = tool_specs(
            enabled=True, allowlisted=False, batch=4, automatic=True, models=["nai4", "nai5"]
        )
        generate = next(tool for tool in specs if tool.name == "nai_generate")
        properties = generate.properties
        self.assertIn("k_euler", properties["sampler"]["enum"])
        self.assertIn("k_dpmpp_sde", properties["sampler"]["enum"])
        self.assertEqual(
            properties["noise_schedule"]["enum"],
            ["karras", "exponential", "polyexponential"],
        )
        self.assertEqual(
            properties["uc_preset"]["enum"],
            ["heavy", "light", "humanFocus", "furryFocus", "none"],
        )
        self.assertEqual(properties["cfg_rescale"]["maximum"], 1)
        self.assertEqual(properties["variety_plus"]["type"], "boolean")


if __name__ == "__main__":
    unittest.main()
