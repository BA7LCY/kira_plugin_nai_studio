"""素材入口验证归属、并发版本和真实输入字节，不发送远端请求。"""

import base64
import io
import unittest

from core.chat import MessageChain
from core.chat.message_elements import Image
from kira_plugin_nai_studio.core.assets import AssetInUse, AssetMissing, CreationConflict
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.search import handle
from kira_plugin_nai_studio.main import PLUGIN_ID
from kira_plugin_nai_studio.tests import test_studio as fixtures
from PIL import Image as PillowImage


def picture(format="PNG"):
    output = io.BytesIO()
    PillowImage.new("RGB", (64, 64), "red").save(output, format=format)
    return output.getvalue()


class MaterialToolTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown
    finish = fixtures.PluginTests.finish

    def caller(self, user="alice"):
        return self.plugin.invocations.capture(fixtures.event(user=user)).context.caller

    def save(self, name="paint", user="alice", mode="vibe", data=None):
        return self.plugin.asset_service.save_image(self.caller(user), data or picture(), name, mode=mode)

    async def test_attachment_save_preserves_jpeg_and_does_not_generate(self):
        data = picture("JPEG")
        event = fixtures.event(user="alice")
        event.messages[0].chain = MessageChain([Image("base64://" + base64.b64encode(data).decode())])
        saved = await self.plugin.nai_assets(event, asset_action="save", name="油画", asset_mode="vibe")
        _, raw = self.plugin.asset_service.read_image(self.caller(), saved["id"])
        self.assertEqual(raw, data)
        self.assertNotIn("owner", saved)
        self.assertNotIn("image_reference", saved)
        self.plugin.client.generate.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_list_lookup_and_edits_are_owned_and_versioned(self):
        item = self.save(name="油画")
        self.save(name="油画", user="bob")
        event = fixtures.event(user="alice")
        page = await self.plugin.nai_assets(event, query="油", limit=1)
        self.assertEqual(page["total"], 1)
        self.assertEqual(page["items"][0]["id"], item.id)
        updated = await self.plugin.nai_assets(event, asset_action="update", asset="油画",
                                               revision=1, name="画布", favorite=True)
        self.assertEqual(updated["revision"], 2)
        with self.assertRaises(CreationConflict):
            await self.plugin.nai_assets(event, asset_action="update", asset=item.id, revision=1, name="stale")
        with self.assertRaises(AssetMissing):
            await self.plugin.nai_assets(fixtures.event(user="carol"), asset_action="get", asset=item.id)
        with self.assertRaises(ValueError):
            await self.plugin.nai_assets(event, asset_action="delete", asset=item.id)
        self.plugin.client.generate.assert_not_awaited()

    async def test_lookup_rechecks_the_caller_after_waiting(self):
        from unittest.mock import patch

        self.save()
        source = fixtures.event(user="alice")
        original = self.plugin.asset_service.page_assets

        def changed(caller, **options):
            result = original(caller, **options)
            source.messages[-1].sender = fixtures.event(user="bob").messages[-1].sender
            return result

        with patch.object(self.plugin.asset_service, "page_assets", side_effect=changed), self.assertRaises(ValueError):
            await self.plugin.nai_assets(source)

    async def test_named_vibe_reuses_original_bytes_and_original_owner(self):
        data = picture("JPEG")
        item = self.save(data=data)
        event = fixtures.event(user="alice")
        await self.plugin.nai_generate(event, prompt="a tree", asset="paint")
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        self.assertTrue(request.vibe)
        self.assertFalse(request.reference)
        self.assertEqual(self.plugin.client.generate.await_args.kwargs["vibe_image"], data)
        self.assertEqual(self.plugin.repo.jobs()[0]["owner"], self.caller().owner)
        self.assertEqual(self.plugin.repo.jobs()[0]["vibe"], [item.image_reference])
        with self.assertRaises(AssetInUse):
            self.plugin.asset_service.delete_asset(self.caller(), item.id, expected_revision=1)

    async def test_named_image_uses_the_existing_img2img_pipeline(self):
        self.save(mode="image")
        await self.plugin.nai_generate(fixtures.event(user="alice"), prompt="a tree", asset="paint")
        await self.finish()
        request, raw = self.plugin.client.generate.await_args.args[:2]
        self.assertTrue(request.reference)
        self.assertFalse(request.vibe)
        self.assertTrue(raw.startswith(b"\x89PNG"))
        self.assertEqual(self.plugin.asset_service.resolve_asset(self.caller(), "paint").width, 64)

    async def test_named_director_uses_a_single_aligned_picture(self):
        self.save(mode="director")
        await self.plugin.nai_generate(fixtures.event(user="alice"), prompt="a tree", model="nai4", asset="paint")
        await self.finish()
        call = self.plugin.client.generate.await_args
        self.assertEqual(len(call.args[0].director), 1)
        self.assertEqual(len(call.kwargs["director_images"]), 1)
        self.assertFalse(call.args[0].reference)
        self.assertFalse(call.args[0].vibe)

    async def test_missing_foreign_and_conflicting_inputs_never_generate(self):
        item = self.save()
        for options in ({"asset": "missing"}, {"asset": item.id, "image_index": 1},
                        {"asset": item.id, "asset_mode": "invalid"},
                        {"asset": item.id, "asset_mode": "image", "vibe": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                await self.plugin.nai_generate(fixtures.event(user="alice"), prompt="a tree", **options)
        with self.assertRaises(AssetMissing):
            await self.plugin.nai_generate(fixtures.event(user="bob"), prompt="a tree", asset=item.id)
        self.plugin.repo.reference_path(item.image_reference).unlink()
        with self.assertRaises(ValueError):
            await self.plugin.nai_generate(fixtures.event(user="alice"), prompt="a tree", asset=item.id)
        self.plugin.client.generate.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_unsupported_model_and_bad_selector_do_not_generate(self):
        item = self.save()
        self.plugin.plugin_cfg["access"]["mode"] = "public"
        for options in ({"asset": item.id, "model": "nai5"}, {"asset": {}},
                        {"asset": item.id, "asset_mode": False}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                await self.plugin.nai_generate(fixtures.event(user="alice"), prompt="a tree", **options)
        self.plugin.client.generate.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_gallery_save_only_accepts_accessible_generated_images(self):
        owner = self.caller().owner
        job = self.plugin.repo.enqueue([{"owner": owner, "sid": "qq:gm:group"}])[0]
        self.plugin.repo.write_image(job["id"], picture("JPEG"))
        self.plugin.repo.transition(job, "done")
        result = await self.plugin.nai_assets(fixtures.event(user="alice"), asset_action="save",
                                              name="旧图", image=handle(job["id"]))
        self.assertEqual(result["width"], 64)
        with self.assertRaises(ValueError):
            await self.plugin.nai_assets(fixtures.event(user="bob"), asset_action="save", name="偷图", image=handle(job["id"]))
        self.plugin.client.generate.assert_not_awaited()


class MaterialApiTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.ApiTests.asyncSetUp
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    def path(self, suffix=""):
        return f"/api/plugin/{PLUGIN_ID}/assets{suffix}"

    async def upload(self, name="blue", data=None):
        self.http.cookies.set("kira_token", self.token)
        response = await self.http.post(self.path("/upload"), params={"name": name, "mode": "vibe"}, content=data or picture("JPEG"))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    async def test_real_auth_and_webchat_owner_roundtrip(self):
        self.assertEqual((await self.http.get(self.path())).status_code, 401)
        saved = await self.upload()
        caller = self.plugin.invocations.web_caller()
        asset = self.plugin.asset_service.get_asset(caller, saved["id"])
        self.assertEqual(caller.owner, CallerIdentity("webchat", "admin", "webchat:dm:admin").owner)
        self.assertEqual(asset.owner, caller.owner)
        response = await self.http.get(self.path("/" + saved["id"] + "/image"))
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.content, picture("JPEG"))
        other = type(caller)("qq", "alice", "qq:gm:room")
        foreign = self.plugin.asset_service.save_image(other, picture(), "foreign")
        page = (await self.http.get(self.path(), params={"owner": other.owner})).json()
        self.assertEqual(page["total"], 1)
        self.assertEqual((await self.http.get(self.path("/" + foreign.id))).status_code, 404)

    async def test_versions_and_forbidden_fields_are_rejected(self):
        item = await self.upload()
        path = self.path("/" + item["id"])
        updated = await self.http.put(path, json={"revision": 1, "name": "changed", "tags": ["a"]})
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual((await self.http.put(path, json={"revision": 1, "name": "stale"})).status_code, 409)
        self.assertEqual((await self.http.put(path, json={"revision": True, "name": "wrong"})).status_code, 422)
        self.assertEqual((await self.http.put(path, json={"revision": 2, "owner": "other"})).status_code, 422)
        self.assertEqual((await self.http.put(path, json={"revision": 2, "name": None})).status_code, 422)
        self.assertEqual((await self.http.delete(path, params={"revision": 1})).status_code, 409)
        self.assertEqual((await self.http.delete(path, params={"revision": 2})).json(), {"deleted": True})

    async def test_invalid_upload_and_page_have_no_side_effects(self):
        self.http.cookies.set("kira_token", self.token)
        response = await self.http.post(self.path("/upload"), params={"name": "bad"}, content=b"invalid")
        self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual((await self.http.get(self.path(), params={"limit": 0})).status_code, 422)
        self.assertEqual((await self.http.get(self.path(), params={"query": "x" * 201})).status_code, 422)
        self.assertEqual((await self.http.get(self.path())).json()["items"], [])

    async def test_thumbnail_and_closed_service_keep_the_same_ownership_rules(self):
        item = await self.upload()
        thumbnail = await self.http.get(self.path("/" + item["id"] + "/thumbnail"))
        self.assertEqual(thumbnail.status_code, 200, thumbnail.text)
        self.assertEqual(thumbnail.headers["content-type"], "image/webp")
        self.assertEqual(thumbnail.headers["cache-control"], "no-store")
        self.assertEqual(PillowImage.open(io.BytesIO(thumbnail.content)).format, "WEBP")
        self.assertEqual((await self.http.get(self.path("/" + item["id"] + "/image"))).content, picture("JPEG"))
        self.plugin.invocations.close()
        self.assertEqual((await self.http.get(self.path())).status_code, 503)

    async def test_new_entry_comments_describe_only_local_functional_boundaries(self):
        import ast
        import re
        import tokenize
        from pathlib import Path

        for path in (fixtures.source("asset_api.py"), Path(__file__)):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            comments = [token.string for token in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline) if token.type == tokenize.COMMENT]
            comments += [text for node in ast.walk(tree) if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and (text := ast.get_docstring(node))]
            for comment in comments:
                self.assertRegex(comment, r"[\u4e00-\u9fff]")
                self.assertIsNone(re.search(r"参考|借鉴|模仿|Kira|AstrBot|WOF|W\.O\.F|Flutter|Riverpod", comment, re.I))

    async def test_gallery_copy_respects_existing_admin_gallery_and_creates_own_asset(self):
        job = self.plugin.repo.enqueue([{"owner": "someone", "sid": "qq:gm:room"}])[0]
        data = picture()
        self.plugin.repo.write_image(job["id"], data)
        self.plugin.repo.transition(job, "done")
        self.http.cookies.set("kira_token", self.token)
        response = await self.http.post(self.path("/from-gallery"), json={"task_id": job["id"], "name": "old"})
        self.assertEqual(response.status_code, 200, response.text)
        asset = self.plugin.asset_service.get_asset(self.plugin.invocations.web_caller(), response.json()["id"])
        self.assertEqual(self.plugin.repo.reference_path(asset.image_reference).read_bytes(), data)
        response = await self.http.post(self.path("/from-gallery"), json={"task_id": "missing", "name": "bad"})
        self.assertEqual(response.status_code, 404, response.text)
