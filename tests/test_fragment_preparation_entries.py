"""共享准备的实际认证和聊天入口；只使用合成数据。"""

import json
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, patch

from kira_plugin_nai_studio.core.fragment_preparation import FragmentPreparationService
from kira_plugin_nai_studio.main import PLUGIN_ID
from kira_plugin_nai_studio.tests import test_studio as fixtures


def library(repo):
    loaded = repo.presets()
    repo.save_presets(loaded["revision"], {"presets": [], "fragments": [{
        "id": "hair", "name": "hair", "category": "character", "model": "nai4", "prompt": "old_hair",
        "selection_mode": "sequence", "choices": ["red_hair, 640x384", "blue_hair, 384x640"],
    }]})


class PreparationApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await fixtures.ApiTests.asyncSetUp(self)
        library(self.plugin.repo)
        self.plugin.plugin_cfg["nai4"]["negative_prompt"] = "red_hair, blue_hair, blurry"
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("准备不能生成"))
        self.path = f"/api/plugin/{PLUGIN_ID}/fragments/prepare"
        self.body = {"prompt": "a tree", "model": "nai4c", "fragments": ["hair"], "count": 2, "seed": 42}

    asyncTearDown = fixtures.ApiTests.asyncTearDown

    async def test_authenticated_real_pipeline_is_readonly_and_keeps_per_image_fields(self):
        self.assertEqual((await self.http.post(self.path, json=self.body)).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        original = self.plugin.repo.presets()
        response = await self.http.post(self.path, json=self.body)
        self.assertEqual(response.status_code, 200, response.text)
        value = response.json()
        self.assertIn("尚未生成", value["状态"])
        self.assertEqual([item["request"]["seed"] for item in value["pictures"]], [42, 43])
        self.assertEqual([item["fragments"][0]["position"] for item in value["pictures"]], [0, 1])
        self.assertEqual([(item["request"]["width"], item["request"]["height"]) for item in value["pictures"]], [(640, 384), (384, 640)])
        self.assertNotIn("owner", value)
        self.assertTrue(all("reference" not in item["request"] for item in value["pictures"]))
        self.assertEqual(self.plugin.repo.presets(), original)
        self.assertEqual(self.plugin.repo.jobs(), [])
        with self.plugin.repo.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM fragment_cursors").fetchone()[0], 0)
        self.plugin.client.generate.assert_not_awaited()

    async def test_strict_fields_and_batch_limit_do_not_write_or_generate(self):
        self.http.cookies.set("kira_token", self.token)
        for changes in ({"owner": "foreign"}, {"target": {}}, {"asset": "image"}, {"reference": "a" * 64},
                        {"count": True}, {"seed": False}, {"fragments": "hair"}, {"model": "bad"}, {"preset": "missing"}):
            with self.subTest(changes=changes):
                response = await self.http.post(self.path, json={**self.body, **changes})
                self.assertEqual(response.status_code, 422, response.text)
        self.plugin.plugin_cfg["queue"]["batch"] = 1
        self.assertEqual((await self.http.post(self.path, json=self.body)).status_code, 422)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_unloaded_and_changed_caller_after_read_are_rejected(self):
        self.http.cookies.set("kira_token", self.token)
        original = self.plugin._fragment_http_options
        current = self.plugin.invocations.web_caller()
        other = replace(current, permission_session_id="changed")
        def changed(*args):
            result = original(*args)
            self.plugin.fragment_preparation_api._caller = lambda: other
            return result
        with patch.object(self.plugin.fragment_preparation_api, "options", side_effect=changed):
            response = await self.http.post(self.path, json=self.body)
        self.assertEqual(response.status_code, 503, response.text)
        self.plugin.fragment_preparation_api._caller = self.plugin.invocations.web_caller
        self.plugin.invocations.close()
        self.assertEqual((await self.http.post(self.path, json=self.body)).status_code, 503)
        self.plugin.client.generate.assert_not_awaited()

    async def test_permission_is_checked_again_after_sampling(self):
        self.http.cookies.set("kira_token", self.token)
        current = self.plugin.invocations.web_caller()
        caller = type(current)("chat", "alice", "chat:dm:alice")
        api = self.plugin.fragment_preparation_api
        original_factory = self.plugin._fragment_preparation_service
        def factory():
            service = original_factory()
            actual = service.fragments.prepare
            def denied(*args, **kwargs):
                result = actual(*args, **kwargs)
                self.plugin.plugin_cfg["access"]["mode"] = "private"
                return result
            service.fragments.prepare = denied
            return service
        with patch.object(api, "_caller", return_value=caller), patch.object(api, "service", side_effect=factory):
            response = await self.http.post(self.path, json=self.body)
        self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()


class SharedChatPreparationTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown

    async def test_chat_uses_injected_shared_service_once_for_preview_and_submission(self):
        library(self.plugin.repo)
        factories = []
        def factory(*args):
            service = Mock(wraps=FragmentPreparationService(*args))
            factories.append(service)
            return service
        self.plugin.services = replace(self.plugin.services, fragment_preparation=factory)
        self.plugin.worker.spawn = Mock()
        batch = fixtures.event()
        preview = json.loads(await self.plugin.nai_generate(batch, prompt="a tree", model="nai4c", preset="none",
                                                          fragments=["hair"], count=2, preview=True))
        self.assertEqual(len(preview["逐图"]), 2)
        result = json.loads(await self.plugin.nai_generate(batch, prompt="a tree", model="nai4c", preset="none",
                                                         fragments=["hair"], count=2))
        self.assertEqual(result["状态"], "已提交")
        self.assertEqual(len(factories), 1)
        factories[0].prepare.assert_called_once()
        self.assertEqual(len(self.plugin.repo.jobs()), 2)
        self.plugin.client.generate.assert_not_awaited()
