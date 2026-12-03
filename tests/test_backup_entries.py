"""备份用户入口只使用合成数据，验证认证、归属和增量结果。"""

import io
import json
import unittest
import zipfile
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, patch

from kira_plugin_nai_studio.main import PLUGIN_ID
from kira_plugin_nai_studio.tests import test_studio as fixtures
from PIL import Image


class Stream:
    def __init__(self, chunks, changed=None):
        self.chunks = chunks
        self.changed = changed

    async def stream(self):
        for chunk in self.chunks:
            yield chunk
            if self.changed:
                self.changed()


class BackupEntryTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    async def asyncSetUp(self):
        await fixtures.ApiTests.asyncSetUp(self)
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("unexpected generation"))

    def path(self, action):
        return f"/api/plugin/{PLUGIN_ID}/creation-backup/{action}"

    def seed(self, caller=None):
        caller = caller or self.plugin.invocations.web_caller()
        output = io.BytesIO()
        Image.new("RGB", (8, 8), "red").save(output, format="JPEG")
        asset = self.plugin.asset_service.save_image(caller, output.getvalue(), "paint", identity="picture")
        return caller, asset, output.getvalue()

    async def test_authentication_and_public_limits_do_not_read_settings(self):
        for method, suffix in (("GET", "info"), ("GET", "export"), ("POST", "import")):
            self.assertEqual((await self.http.request(method, self.path(suffix))).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        result = await self.http.get(self.path("info"))
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["mode"], "append")
        self.assertEqual(result.json()["archive_bytes"], 128 * 1048576)
        self.assertNotIn("owner", result.json())
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_download_and_append_keep_original_bytes_and_other_users(self):
        caller, asset, image = self.seed()
        foreign = type(caller)("qq", "alice", "qq:gm:room")
        self.seed(foreign)
        self.http.cookies.set("kira_token", self.token)
        created = await self.http.post(f"/api/plugin/{PLUGIN_ID}/recipes", json={
            "name": "plan", "request": {"model": "nai4", "prompt": "a tree", "seed": 42},
            "inputs": {"image": asset.id}, "seed_policy": "fixed",
        })
        self.assertEqual(created.status_code, 200, created.text)
        plan = created.json()
        original = self.plugin.asset_service.get_asset(caller, asset.id)
        path = self.plugin.repo.reference_path(asset.image_reference)
        timestamp = path.stat().st_mtime_ns
        self.http.cookies.set("kira_token", self.token)
        response = await self.http.get(self.path("export"), params={"owner": foreign.owner})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "application/zip")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertIn('filename="nai-studio-creation.zip"', response.headers["content-disposition"])
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            document = json.loads(archive.read("creation.json"))
            self.assertEqual(document["version"], 2)
            self.assertNotIn("owner", json.dumps(document))
            sections = document["sections"]
            self.assertEqual(len(sections["assets"]), 1)
            self.assertEqual(len(sections["recipes"]), 1)
            originals = [archive.read(name) for name in archive.namelist() if name.startswith("images/")]
            self.assertEqual(originals, [image])
        result = await self.http.post(self.path("import"), content=response.content, headers={"Content-Type": "application/zip"})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual((result.json()["assets"], result.json()["recipes"]), (1, 1))
        self.assertNotEqual(result.json()["asset_ids"][asset.id], asset.id)
        imported_plan = self.plugin.recipe_service.get(caller, result.json()["recipe_ids"][plan["id"]])
        self.assertEqual(imported_plan.inputs.image, result.json()["asset_ids"][asset.id])
        self.assertEqual(self.plugin.asset_service.get_asset(caller, asset.id), original)
        self.assertEqual(path.stat().st_mtime_ns, timestamp)
        self.assertEqual(self.plugin.asset_service.read_image(caller, asset.id)[1], image)
        self.assertEqual(self.plugin.asset_service.page_assets(foreign)["total"], 1)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_bad_archive_and_oversized_stream_do_not_import(self):
        caller, _, _ = self.seed()
        self.http.cookies.set("kira_token", self.token)
        before = self.plugin.asset_service.page_assets(caller)
        result = await self.http.post(self.path("import"), content=b'{"owner":"someone"}')
        self.assertEqual(result.status_code, 422)
        self.assertEqual(self.plugin.asset_service.page_assets(caller), before)
        self.plugin.backup_service.limits = replace(self.plugin.backup_service.limits, archive_bytes=4)
        with patch.object(self.plugin.backup_service, "import_archive", Mock()) as run:
            with self.assertRaises(Exception) as caught:
                await self.plugin.backup_api.import_archive(Stream([b"123", b"45"]))
            self.assertEqual(caught.exception.status_code, 413)
            run.assert_not_called()

    async def test_changed_caller_during_upload_is_rejected_before_import(self):
        caller = self.plugin.invocations.web_caller()
        other = type(caller)("qq", "other", "qq:gm:room")
        current = [caller]
        self.plugin.backup_api._caller = lambda: current[0]
        with patch.object(self.plugin.backup_service, "import_archive", Mock()) as run:
            with self.assertRaises(Exception) as caught:
                await self.plugin.backup_api.import_archive(Stream([b"data"], lambda: current.__setitem__(0, other)))
            self.assertEqual(caught.exception.status_code, 503)
            run.assert_not_called()

    async def test_closed_adapter_rejects_all_endpoints(self):
        self.http.cookies.set("kira_token", self.token)
        self.plugin.invocations.close()
        for method, suffix in (("GET", "info"), ("GET", "export"), ("POST", "import")):
            self.assertEqual((await self.http.request(method, self.path(suffix), content=b"bad")).status_code, 503)

    async def test_new_comments_only_explain_local_functional_boundaries(self):
        import ast
        import re
        import tokenize
        from pathlib import Path

        for path in (fixtures.source("backup_api.py"), Path(__file__)):
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
            comments = [token.string for token in tokenize.generate_tokens(io.StringIO(text).readline) if token.type == tokenize.COMMENT]
            comments += [value for node in ast.walk(tree)
                         if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                         and (value := ast.get_docstring(node))]
            for comment in comments:
                self.assertRegex(comment, r"[\u4e00-\u9fff]")
                self.assertIsNone(re.search(r"参考|借鉴|模仿|Kira|AstrBot|WOF|W\.O\.F|Flutter|Riverpod", comment, re.I))
