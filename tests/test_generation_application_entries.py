"""真实插件使用可替换组装服务，预览不入队，提交仍严格校验归属。"""

import json
import unittest
from dataclasses import replace
from unittest.mock import Mock

from kira_plugin_nai_studio.core.generation_application import GenerationApplication
from kira_plugin_nai_studio.tests import test_studio as fixtures


class GenerationApplicationEntryTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown
    finish = fixtures.PluginTests.finish

    async def test_injected_service_composes_preview_and_actual_jobs(self):
        app = Mock(wraps=GenerationApplication())
        factory = Mock(return_value=app)
        self.plugin.services = replace(self.plugin.services, generation_application=factory)
        preview = json.loads(await self.plugin.nai_generate(fixtures.event(), prompt="a tree", preview=True, count=2))
        self.assertEqual(preview["状态"], "预览")
        app.compose.assert_called_once()
        app.jobs.assert_not_called()
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
        result = json.loads(await self.plugin.nai_generate(fixtures.event(), prompt="a tree", count=2, seed=42))
        self.assertEqual(result["状态"], "已提交")
        self.assertEqual(app.compose.call_count, 2)
        app.jobs.assert_called_once()
        self.assertEqual(sorted(job["request"]["seed"] for job in self.plugin.repo.jobs()), [42, 43])
        await self.finish()
        self.assertEqual(self.plugin.client.generate.await_count, 2)
        self.assertTrue(all(call.args[0].prompt == preview["正向"] for call in self.plugin.client.generate.await_args_list))

    async def test_injected_builder_cannot_bypass_actual_queue_ownership(self):
        real = GenerationApplication()
        app = Mock(wraps=real)
        def bad_jobs(*args, **kwargs):
            jobs = real.jobs(*args, **kwargs)
            jobs[0]["target"]["sender"]["user_id"] = "another-user"
            return jobs
        app.jobs.side_effect = bad_jobs
        self.plugin.services = replace(self.plugin.services, generation_application=lambda: app)
        with self.assertRaisesRegex(ValueError, "原用户或原聊天"):
            await self.plugin.nai_generate(fixtures.event(), prompt="a tree")
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()
