"""图库筛选的实际认证入口回归，使用合成数据且不生成。"""

import unittest
from dataclasses import asdict
from unittest.mock import AsyncMock, patch

from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.main import PLUGIN_ID
from kira_plugin_nai_studio.tests import test_studio as fixtures
from kira_plugin_nai_studio.tests.test_recipe_entries import picture


class GalleryQueryApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await fixtures.ApiTests.asyncSetUp(self)
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("图库筛选不能生成"))

    asyncTearDown = fixtures.ApiTests.asyncTearDown

    def finish(self, owner, prompt, batch):
        item = self.plugin.repo.enqueue([{"owner": owner, "request": asdict(ImageRequest("nai4c", prompt)),
                                          "batch": batch}])[0]
        self.plugin.repo.write_image(item["id"], picture("PNG"))
        return item

    async def test_authenticated_filters_and_old_listing_keep_same_gallery(self):
        endpoint = f"/api/plugin/{PLUGIN_ID}/gallery"
        caller = self.plugin.invocations.web_caller()
        wanted = self.finish(caller.owner, "blue flower", "group-one")
        other = self.finish("other", "red flower", "group-two")
        self.assertEqual((await self.http.get(endpoint, params={"query": "flower"})).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        value = (await self.http.get(endpoint)).json()
        self.assertEqual(value["total"], 2)
        self.assertEqual({item["id"] for item in value["items"]}, {wanted["id"], other["id"]})
        response = await self.http.get(endpoint, params={"query": "blue, flower", "batch": "group-one"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["total"], 1)
        self.assertEqual(response.json()["items"][0]["batch"], "group-one")
        self.assertEqual(self.plugin.repo.job(wanted["id"], caller.owner)["request"]["prompt"], "blue flower")
        self.plugin.client.generate.assert_not_awaited()

    async def test_bad_filters_have_422_and_favorites_remain_server_side(self):
        self.http.cookies.set("kira_token", self.token)
        endpoint = f"/api/plugin/{PLUGIN_ID}/gallery"
        caller = self.plugin.invocations.web_caller()
        item = self.finish(caller.owner, "needle", "batch")
        self.plugin.repo.favorite_gallery_image(item["id"], True)
        self.assertEqual((await self.http.get(endpoint, params={"favorites": "true", "query": "needle"})).json()["total"], 1)
        for parameters in ({"date_from": "wrong"}, {"date_to": "2026-02-30"}, {"query": "x" * 513},
                           {"batch": "x" * 81}, {"date_from": "2026-11-22", "date_to": "2026-11-20"}):
            with self.subTest(parameters=parameters):
                response = await self.http.get(endpoint, params=parameters)
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual((await self.http.get(endpoint, params={"batch": "' OR 1=1 --"})).json()["total"], 0)
        self.assertEqual(len(self.plugin.repo.jobs()), 1)

    async def test_non_admin_caller_cannot_select_foreign_owner(self):
        self.http.cookies.set("kira_token", self.token)
        endpoint = f"/api/plugin/{PLUGIN_ID}/gallery"
        current = self.plugin.invocations.web_caller()
        caller = type(current)("chat", "alice", "chat:dm:alice")
        own = self.finish(caller.owner, "needle", "shared")
        self.finish("foreign", "needle", "shared")
        with patch.object(self.plugin.invocations, "web_caller", return_value=caller):
            response = await self.http.get(endpoint, params={"query": "needle", "owner": "foreign", "batch": "shared"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([item["id"] for item in response.json()["items"]], [own["id"]])

    async def test_closed_or_changed_source_after_query_is_rejected(self):
        self.http.cookies.set("kira_token", self.token)
        endpoint = f"/api/plugin/{PLUGIN_ID}/gallery"
        original = self.plugin.repo.gallery
        def closed(*args, **kwargs):
            result = original(*args, **kwargs)
            self.plugin.invocations.close()
            return result
        with patch.object(self.plugin.repo, "gallery", side_effect=closed):
            response = await self.http.get(endpoint, params={"query": "needle"})
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual((await self.http.get(endpoint)).status_code, 503)
