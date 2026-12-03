"""比较实际认证入口只读取已授权图片，不修改任务或请求。"""

import io
import unittest
from dataclasses import asdict
from unittest.mock import AsyncMock, patch

from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.main import PLUGIN_ID
from kira_plugin_nai_studio.tests import test_studio as fixtures
from PIL import Image, PngImagePlugin


def image(comment=None):
    buffer = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if comment is not None:
        info.add_text("Comment", comment)
    Image.new("RGB", (4, 6), "blue").save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


class GalleryComparisonApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await fixtures.ApiTests.asyncSetUp(self)
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("比较不能生成"))
        self.endpoint = f"/api/plugin/{PLUGIN_ID}/gallery/compare"

    asyncTearDown = fixtures.ApiTests.asyncTearDown

    def finish(self, owner, *, comment=None, request=None):
        request = asdict(ImageRequest("nai4c", "stored", negative_prompt="old", seed=42)) if request is None else request
        job = self.plugin.repo.enqueue([{"owner": owner, "request": request, "seed": 77}])[0]
        self.plugin.repo.write_image(job["id"], image(comment))
        self.plugin.repo.transition(job, "done")
        return job

    async def test_auth_read_only_order_and_actual_metadata_without_defaults(self):
        caller = self.plugin.invocations.web_caller()
        one = self.finish(caller.owner, comment='{"prompt":"actual", "uc":"", "seed":0, "width":512}')
        two = self.finish(caller.owner, request={})
        payload = {"ids": [two["id"], one["id"]]}
        self.assertEqual((await self.http.post(self.endpoint, json=payload)).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        before = self.plugin.repo.jobs()
        response = await self.http.post(self.endpoint, json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        value = response.json()
        self.assertEqual([item["id"] for item in value["items"]], payload["ids"])
        self.assertEqual(value["items"][1]["fields"]["seed"], 0)
        self.assertEqual(value["items"][1]["fields"]["negative_prompt"], "")
        self.assertNotIn("width", value["items"][0]["fields"])
        self.assertEqual(self.plugin.repo.jobs(), before)
        self.plugin.client.generate.assert_not_awaited()

    async def test_bad_body_and_missing_images_fail_without_partial_data(self):
        self.http.cookies.set("kira_token", self.token)
        caller = self.plugin.invocations.web_caller()
        one, two = self.finish(caller.owner), self.finish(caller.owner)
        for payload in ({"ids": [one["id"]]}, {"ids": [one["id"], one["id"]]},
                        {"ids": [one["id"], "../x"]}, {"ids": [one["id"], two["id"]], "owner": "foreign"}):
            with self.subTest(payload=payload):
                self.assertEqual((await self.http.post(self.endpoint, json=payload)).status_code, 422)
        self.assertEqual((await self.http.post(self.endpoint, json={"ids": [one["id"], "missing"]})).status_code, 404)

    async def test_foreign_owner_and_source_change_are_rejected(self):
        self.http.cookies.set("kira_token", self.token)
        current = self.plugin.invocations.web_caller()
        actor = type(current)("chat", "alice", "chat:dm:alice")
        one, two = self.finish(actor.owner), self.finish("foreign")
        with patch.object(self.plugin.gallery_comparison_api, "_caller", return_value=actor):
            response = await self.http.post(self.endpoint, json={"ids": [one["id"], two["id"]]})
        self.assertEqual(response.status_code, 404)
        two = self.finish(current.owner)
        read = self.plugin.gallery_comparison.read_item
        def closed(*args):
            result = read(*args)
            self.plugin.invocations.close()
            return result
        with patch.object(self.plugin.gallery_comparison, "read_item", side_effect=closed):
            response = await self.http.post(self.endpoint, json={"ids": [one["id"], two["id"]]})
        self.assertEqual(response.status_code, 503, response.text)
