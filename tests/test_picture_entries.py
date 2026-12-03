"""图片只准备入口验证来源、明确字段和原聊天归属，不调用生成。"""

import io
import json
import unittest
from dataclasses import asdict
from unittest.mock import AsyncMock, patch

from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.search import handle
from kira_plugin_nai_studio.main import PLUGIN_ID
from kira_plugin_nai_studio.tests import test_studio as fixtures
from PIL import Image as PillowImage
from PIL.PngImagePlugin import PngInfo


def png(values=None):
    output = io.BytesIO()
    info = PngInfo()
    if values is not None:
        info.add_text("Comment", json.dumps(values))
    PillowImage.new("RGB", (64, 64), "red").save(output, "PNG", pnginfo=info)
    return output.getvalue()


def base():
    return asdict(ImageRequest("nai4", "local prompt", seed=42, width=512, height=512, negative_prompt="local negative"))


class PictureToolTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown

    def caller(self, user="alice"):
        return self.plugin.invocations.capture(fixtures.event(user=user)).context.caller

    def gallery(self, user="alice"):
        request = asdict(ImageRequest("nai4", "actual source", seed=77, steps=24))
        job = self.plugin.repo.enqueue([{"request":request, "owner":self.caller(user).owner,
                                        "sid":"qq:gm:group", "batch":"picture-test", "action":"generate"}])[0]
        self.plugin.repo.transition(job, "done")
        self.plugin.repo.write_image(job["id"], png({"prompt":"wrong metadata", "seed":1}))
        return job

    async def test_gallery_uses_its_actual_request_and_does_not_generate(self):
        item = self.gallery()
        result = await self.plugin.nai_recipes(fixtures.event(user="alice"), recipe_action="apply_image",
                                              image=handle(item["id"]), base=base(), recipe_mode="parameters",
                                              overrides={"seed":0, "negative_prompt":""})
        self.assertEqual(result["request"]["prompt"], "local prompt")
        self.assertEqual(result["request"]["steps"], 24)
        self.assertEqual(result["request"]["seed"], 0)
        self.assertEqual(result["request"]["negative_prompt"], "")
        self.assertNotIn("reference", result["request"])
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        self.plugin.client.generate.assert_not_awaited()
        with self.assertRaises(ValueError):
            await self.plugin.nai_recipes(fixtures.event(user="bob"), recipe_action="apply_image",
                                         image=handle(item["id"]), base=base())

    async def test_named_asset_uses_only_embedded_fields_and_never_last_image(self):
        asset = self.plugin.asset_service.save_image(self.caller(), png({"prompt":"a cat", "seed":0, "sm":False, "uc":""}), "source")
        self.plugin.repo.save_state(self.caller().owner, {"last":{**base(), "prompt":"unrelated history"}})
        result = await self.plugin.nai_recipes(fixtures.event(user="alice"), recipe_action="apply_image",
                                              asset=asset.id, base=base(), recipe_mode="prompts")
        self.assertEqual(result["request"]["prompt"], "a cat")
        self.assertEqual(result["request"]["negative_prompt"], "")
        self.assertEqual(result["request"]["seed"], 42)
        plain = self.plugin.asset_service.save_image(self.caller(), png(), "no info")
        with self.assertRaisesRegex(ValueError, "没有可套用"):
            await self.plugin.nai_recipes(fixtures.event(user="alice"), recipe_action="apply_image", asset=plain.id, base=base())
        self.plugin.client.generate.assert_not_awaited()

    async def test_attachment_and_mutated_caller_are_checked(self):
        path = self.plugin.repo.root / "picture-source.png"
        path.write_bytes(png({"prompt":"attached", "seed":0}))
        event = fixtures.event(user="alice", images=True)
        with patch.object(self.plugin, "load_picture", AsyncMock(return_value=path)):
            result = await self.plugin.nai_recipes(event, recipe_action="apply_image", base=base())
        self.assertEqual(result["request"]["prompt"], "attached")
        self.assertEqual(result["source_kind"], "attachment")
        self.assertEqual(result["request"]["seed"], 0)
        original = self.plugin._picture_request_source
        item = self.gallery()
        def changed(actor, kind, source):
            value = original(actor, kind, source)
            event.messages[-1].sender.user_id = "bob"
            return value
        self.plugin.picture_service.read_source = changed
        with self.assertRaises(ValueError):
            await self.plugin.nai_recipes(event, recipe_action="apply_image", image=handle(item["id"]), base=base())
        self.plugin.client.generate.assert_not_awaited()


class PictureApiTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.ApiTests.asyncSetUp
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    async def test_auth_body_and_source_guards(self):
        endpoint = f"/api/plugin/{PLUGIN_ID}/picture-source/apply"
        payload = {"source_kind":"asset", "source":"missing", "base":base()}
        self.assertEqual((await self.http.post(endpoint, json=payload)).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        self.assertEqual((await self.http.post(endpoint, json=payload)).status_code, 404)
        for change in ({"owner":"someone"}, {"source_kind":"attachment"}, {"base":None}, {"explicit":{"reference":"a" * 64}}):
            self.assertEqual((await self.http.post(endpoint, json={**payload, **change})).status_code, 422)

    async def test_only_prepares_public_fields_and_shutdown_rejects(self):
        self.http.cookies.set("kira_token", self.token)
        actor = self.plugin.invocations.web_caller()
        item = self.plugin.asset_service.save_image(actor, png({"prompt":"source", "seed":0, "uc":""}), "picture")
        endpoint = f"/api/plugin/{PLUGIN_ID}/picture-source/apply"
        payload = {"source_kind":"asset", "source":item.id, "base":base(), "mode":"all"}
        before = self.plugin.repo.document()
        response = await self.http.post(endpoint, json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["request"]["seed"], 0)
        self.assertEqual(data["request"]["prompt"], "source")
        self.assertNotIn("reference", data["request"])
        self.assertNotIn("owner", data)
        self.assertIn("steps", data["missing_fields"])
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.assertEqual(self.plugin.repo.document(), before)
        self.plugin.invocations.close()
        self.assertEqual((await self.http.post(endpoint, json=payload)).status_code, 503)
