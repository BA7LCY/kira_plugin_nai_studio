"""分块传输接口的合成数据测试。"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import unittest

from kira_plugin_nai_studio.main import PLUGIN_ID
from kira_plugin_nai_studio.tests import test_studio as fixtures
from kira_plugin_nai_studio.tests.test_transfer_streaming import preset
from PIL import Image


class TransferApiTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    async def asyncSetUp(self):
        await fixtures.ApiTests.asyncSetUp(self)
        self.http.cookies.set("kira_token", self.token)

    def path(self, action):
        return f"/api/plugin/{PLUGIN_ID}/transfers/{action}"

    async def create_upload(self, kind, data, *, options=None, chunk_size=None, filename="upload.bin"):
        payload = {"kind": kind, "filename": filename, "size": len(data), "options": options or {}}
        if chunk_size is not None:
            payload["chunk_size"] = chunk_size
        response = await self.http.post(self.path("uploads"), json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    async def put_chunk(self, identity, index, blob, *, digest=None):
        url = self.path(f"uploads/{identity}/chunks/{index}")
        if digest is not None:
            url += f"?sha256={digest}"
        return await self.http.put(url, content=blob)

    async def wait_export(self, identity):
        for _ in range(200):
            response = await self.http.get(self.path(f"exports/{identity}"))
            self.assertEqual(response.status_code, 200, response.text)
            status = response.json()
            if status["state"] in {"completed", "failed"}:
                return status
            await asyncio.sleep(0.05)
        self.fail("导出任务未在时限内完成")

    async def test_preset_transfer_out_of_order_commit_and_idempotence(self):
        entries = [preset(index, artist_prompt=f"artist {index} " + "x" * 15970) for index in range(10)]
        data = json.dumps({"presets": entries, "fragments": [], "defaults": {}}, ensure_ascii=False).encode("utf-8")
        chunk_size = 65536
        self.assertGreater(len(data), chunk_size * 2)
        before = len(self.plugin.repo.document()["presets"])
        created = await self.create_upload(
            "presets", data, options={"replace": False, "default_model": "nai4"},
            chunk_size=chunk_size, filename="large.json",
        )
        identity = created["id"]
        self.assertEqual(created["state"], "uploading")
        chunks = [data[start:start + chunk_size] for start in range(0, len(data), chunk_size)]

        bad = await self.put_chunk(identity, 0, chunks[0], digest="0" * 64)
        self.assertEqual(bad.status_code, 422, bad.text)
        current = (await self.http.get(self.path(f"uploads/{identity}"))).json()
        self.assertEqual(current["completed"], [])

        first = await self.put_chunk(identity, 1, chunks[1], digest=hashlib.sha256(chunks[1]).hexdigest())
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()["completed"], [1])
        repeated = await self.put_chunk(identity, 1, chunks[1], digest=hashlib.sha256(chunks[1]).hexdigest())
        self.assertEqual(repeated.status_code, 200, repeated.text)
        self.assertEqual(repeated.json()["completed"], [1])

        for index in [number for number in range(len(chunks)) if number != 1]:
            response = await self.put_chunk(
                identity, index, chunks[index], digest=hashlib.sha256(chunks[index]).hexdigest()
            )
            self.assertEqual(response.status_code, 200, response.text)
        ready = (await self.http.get(self.path(f"uploads/{identity}"))).json()
        self.assertEqual(ready["state"], "ready")
        self.assertEqual(ready["uploaded_bytes"], len(data))

        commit = await self.http.post(self.path(f"uploads/{identity}/commit"))
        self.assertEqual(commit.status_code, 200, commit.text)
        result = commit.json()
        self.assertEqual(result["state"], "committed")
        self.assertEqual(result["result"]["added_presets"], 10)
        after = len(self.plugin.repo.document()["presets"])
        self.assertEqual(after - before, 10)

        again = await self.http.post(self.path(f"uploads/{identity}/commit"))
        self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(again.json()["result"], result["result"])
        self.assertEqual(len(self.plugin.repo.document()["presets"]), after)
        chunk_after = await self.put_chunk(
            identity, 0, chunks[0], digest=hashlib.sha256(chunks[0]).hexdigest()
        )
        self.assertEqual(chunk_after.status_code, 200, chunk_after.text)
        self.assertEqual(chunk_after.json()["state"], "committed")

        original = self.plugin.transfer_api._caller
        # 插件由宿主加载成 plugins.*，测试直接用宿主实际加载的调用者类型构造另一个用户。
        identity_type = type(original())
        other = identity_type("webchat", "other", "webchat:dm:other")
        self.plugin.transfer_api._caller = lambda: other
        try:
            isolated = await self.http.get(self.path(f"uploads/{identity}"))
            self.assertEqual(isolated.status_code, 404, isolated.text)
        finally:
            self.plugin.transfer_api._caller = original

    async def test_incomplete_commit_conflict_and_delete(self):
        data = b"abc"
        created = await self.create_upload("presets", data, filename="small.json")
        identity = created["id"]
        conflict = await self.http.post(self.path(f"uploads/{identity}/commit"))
        self.assertEqual(conflict.status_code, 409, conflict.text)
        detail = conflict.json().get("detail")
        self.assertEqual(detail["next"], 0)
        self.assertEqual(detail["completed"], [])

        uploaded = await self.put_chunk(identity, 0, data, digest=hashlib.sha256(data).hexdigest())
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        self.assertEqual(uploaded.json()["state"], "ready")
        deleted = await self.http.delete(self.path(f"uploads/{identity}"))
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual((await self.http.get(self.path(f"uploads/{identity}"))).status_code, 404)

    async def test_upload_limits_and_unknown_kinds(self):
        too_large = await self.http.post(self.path("uploads"), json={
            "kind": "presets", "filename": "huge.json",
            "size": 256 * 1024 * 1024 + 1, "options": {},
        })
        self.assertEqual(too_large.status_code, 422)
        unknown = await self.http.post(self.path("uploads"), json={
            "kind": "unknown", "filename": "file.bin", "size": 1, "options": {},
        })
        self.assertEqual(unknown.status_code, 422)

    async def test_streamed_preset_export_range_and_delete(self):
        incoming = json.dumps({
            "presets": [preset(1), preset(2, model="nai5")],
            "defaults": {"nai4": "style_1"},
        }, ensure_ascii=False).encode("utf-8")
        self.plugin.repo.import_preset_stream(io.BytesIO(incoming))
        created = await self.http.post(self.path("exports"), json={
            "kind": "presets", "filename": "presets.zip", "options": {},
        })
        self.assertEqual(created.status_code, 200, created.text)
        identity = created.json()["id"]
        status = await self.wait_export(identity)
        self.assertEqual(status["state"], "completed", status)
        self.assertGreater(status["size"], 0)

        full = await self.http.get(self.path(f"exports/{identity}/download"))
        self.assertEqual(full.status_code, 200, full.text)
        self.assertEqual(full.headers.get("accept-ranges"), "bytes")
        self.assertTrue(full.headers.get("etag"))
        body = full.content
        self.assertEqual(len(body), status["size"])

        part = await self.http.get(self.path(f"exports/{identity}/download"), headers={"Range": "bytes=10-29"})
        self.assertEqual(part.status_code, 206, part.text)
        self.assertEqual(part.content, body[10:30])
        self.assertEqual(part.headers.get("content-range"), f"bytes 10-29/{len(body)}")
        tail = await self.http.get(self.path(f"exports/{identity}/download"), headers={"Range": "bytes=-5"})
        self.assertEqual(tail.status_code, 206, tail.text)
        self.assertEqual(tail.content, body[-5:])
        invalid = await self.http.get(
            self.path(f"exports/{identity}/download"), headers={"Range": f"bytes={len(body)}-"}
        )
        self.assertEqual(invalid.status_code, 416)
        self.assertEqual(invalid.headers.get("content-range"), f"bytes */{len(body)}")

        retry = await self.http.post(self.path(f"exports/{identity}/retry"))
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertEqual(retry.json()["state"], "completed")
        self.plugin.transfer_store.export_artifact_path(identity).unlink()
        missing = await self.http.get(self.path(f"exports/{identity}/download"))
        self.assertEqual(missing.status_code, 404)
        deleted = await self.http.delete(self.path(f"exports/{identity}"))
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual((await self.http.get(self.path(f"exports/{identity}"))).status_code, 404)

    async def test_backup_transfer_appends_once_and_reports_transfer_limit(self):
        info = await self.http.get(f"/api/plugin/{PLUGIN_ID}/creation-backup/info")
        self.assertEqual(info.status_code, 200, info.text)
        self.assertEqual(info.json()["transfer_archive_bytes"], 1024 * 1024 * 1024)
        caller = self.plugin.invocations.web_caller()
        seed = json.dumps({"presets": [preset(1)]}).encode("utf-8")
        self.plugin.repo.import_preset_stream(io.BytesIO(seed))
        output = io.BytesIO()
        self.plugin.backup_service.export_to(caller, output, sections=["presets"])
        data = output.getvalue()
        self.assertGreater(len(data), 0)
        created = await self.create_upload("backup", data, filename="backup.zip")
        identity = created["id"]
        uploaded = await self.put_chunk(identity, 0, data, digest=hashlib.sha256(data).hexdigest())
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        commit = await self.http.post(self.path(f"uploads/{identity}/commit"))
        self.assertEqual(commit.status_code, 200, commit.text)
        result = commit.json()
        self.assertEqual(result["state"], "committed")
        outcome = result["result"]
        for key in ("assets", "recipes", "presets"):
            self.assertIn(key, outcome)
        again = await self.http.post(self.path(f"uploads/{identity}/commit"))
        self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(again.json()["result"], outcome)

    async def test_asset_transfer_saves_metadata_and_commits_once(self):
        image = io.BytesIO()
        Image.new("RGB", (8, 8), "red").save(image, format="PNG")
        data = image.getvalue()
        caller = self.plugin.invocations.web_caller()
        before = self.plugin.asset_service.page_assets(caller, limit=1)["total"]
        created = await self.create_upload("asset", data, filename="paint.png", options={
            "name": "paint", "mode": "image", "description": "red square",
            "favorite": True, "tags": ["red", "square"],
        })
        identity = created["id"]
        uploaded = await self.put_chunk(identity, 0, data, digest=hashlib.sha256(data).hexdigest())
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        commit = await self.http.post(self.path(f"uploads/{identity}/commit"))
        self.assertEqual(commit.status_code, 200, commit.text)
        result = commit.json()
        self.assertEqual(result["state"], "committed")
        self.assertEqual(result["result"]["name"], "paint")
        self.assertEqual(result["result"]["favorite"], True)
        self.assertEqual(result["result"]["tags"], ["red", "square"])
        after = self.plugin.asset_service.page_assets(caller, limit=1)["total"]
        self.assertEqual(after - before, 1)
        again = await self.http.post(self.path(f"uploads/{identity}/commit"))
        self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(again.json()["result"], result["result"])
        self.assertEqual(self.plugin.asset_service.page_assets(caller, limit=1)["total"], after)


if __name__ == "__main__":
    unittest.main()
