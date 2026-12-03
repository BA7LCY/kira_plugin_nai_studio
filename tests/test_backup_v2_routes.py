"""备份 v2：完整导出带回设置与连接，导入只在配置没被改过时应用。"""

import io
import json
import unittest
import zipfile

from kira_plugin_nai_studio.core.backup_repository import ImportOutcome
from kira_plugin_nai_studio.core.backup_service import BackupImportResult
from kira_plugin_nai_studio.core.providers import load_connections
from kira_plugin_nai_studio.core.settings import revision
from kira_plugin_nai_studio.main import PLUGIN_ID, merge_backup_connections
from kira_plugin_nai_studio.tests import test_studio as fixtures
from PIL import Image

SECTIONS = "assets,recipes,presets,settings,connections"


class MergeTests(unittest.TestCase):
    def entry(self, name, keys=None, proxy="", priority=0):
        return {
            "id": f"id-{name}",
            "name": name,
            "protocol": "native",
            "base_url": f"https://{name}.example/native",
            "keys": list(keys or []),
            "proxy": proxy,
            "stream": False,
            "cost_limit": True,
            "priority": priority,
        }

    def test_same_name_keeps_identity_keys_and_proxy(self):
        current = [self.entry("relay", ["secret"], "http://127.0.0.1:7890")]
        merged = merge_backup_connections(
            current,
            [
                {
                    "name": "RELAY",
                    "protocol": "openai",
                    "address": "https://new.example/v1",
                    "priority": 1,
                },
            ],
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["id"], "id-relay")
        self.assertEqual(merged[0]["keys"], ["secret"])
        self.assertEqual(merged[0]["proxy"], "http://127.0.0.1:7890")
        self.assertEqual(merged[0]["name"], "RELAY")

    def test_new_connection_has_no_keys_and_keeps_address(self):
        merged = merge_backup_connections(
            [],
            [
                {
                    "name": "backup",
                    "protocol": "openai",
                    "address": "https://backup.example/v1",
                    "priority": 4,
                },
            ],
        )
        self.assertEqual(merged[0]["base_url"], "https://backup.example/v1")
        self.assertEqual(merged[0]["protocol"], "openai")
        self.assertEqual(merged[0]["keys"], [])
        self.assertEqual(merged[0]["proxy"], "")
        self.assertEqual(merged[0]["priority"], 4)

    def test_disabled_and_nameless_records_are_skipped(self):
        merged = merge_backup_connections(
            [],
            [
                {"name": "off", "enabled": False},
                {"name": "  "},
                {"name": "on", "protocol": "native", "address": "https://on.example/native"},
            ],
        )
        self.assertEqual([item["name"] for item in merged], ["on"])

    def test_current_connections_come_last_and_keep_their_order(self):
        current = [self.entry("kept"), self.entry("relay", priority=9)]
        merged = merge_backup_connections(
            current,
            [
                {
                    "name": "relay",
                    "protocol": "native",
                    "address": "https://x.example/native",
                    "priority": 1,
                },
                {
                    "name": "brand-new",
                    "protocol": "native",
                    "address": "https://n.example/native",
                    "priority": 2,
                },
            ],
        )
        self.assertEqual([item["name"] for item in merged], ["relay", "brand-new", "kept"])

    def test_too_many_connections_are_refused_not_truncated(self):
        current = [self.entry(f"c{index}") for index in range(12)]
        with self.assertRaises(ValueError) as caught:
            merge_backup_connections(
                current,
                [
                    {
                        "name": "one-more",
                        "protocol": "native",
                        "address": "https://m.example/native",
                    },
                ],
            )
        self.assertIn("连接太多", str(caught.exception))


class BackupV2RouteTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    async def asyncSetUp(self):
        await fixtures.ApiTests.asyncSetUp(self)
        self.http.cookies.set("kira_token", self.token)

    def path(self, action):
        return f"/api/plugin/{PLUGIN_ID}/creation-backup/{action}"

    def seed(self):
        caller = self.plugin.invocations.web_caller()
        output = io.BytesIO()
        Image.new("RGB", (8, 8), "red").save(output, format="JPEG")
        asset = self.plugin.asset_service.save_image(
            caller, output.getvalue(), "paint", identity="picture"
        )
        return caller, asset

    async def configure(self):
        loaded = await self.http.get(f"/api/plugin/{PLUGIN_ID}/config")
        self.assertEqual(loaded.status_code, 200, loaded.text)
        payload = loaded.json()
        config = payload["config"]
        config["connection"]["connections"] = json.dumps(
            [fixtures.connection("conn-1", "https://example.test/v1", "test-key")]
        )
        config["connection"]["chain"] = json.dumps(["conn-1"])
        saved = await self.http.put(
            f"/api/plugin/{PLUGIN_ID}/config",
            json={
                "revision": payload["revision"],
                "config": config,
            },
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        # 保存设置会让宿主重载插件，后续一律用新的实例。
        self.plugin = self.manager.plugin_instances[PLUGIN_ID]

    async def test_full_export_is_v2_and_import_applies_settings(self):
        await self.configure()
        await self.http.put(
            f"/api/plugin/{PLUGIN_ID}/presets",
            json={
                "revision": 0,
                "presets": [fixtures.preset()],
                "defaults": {"nai4": "guaji_nai4"},
            },
        )
        caller, asset = self.seed()
        created = await self.http.post(
            f"/api/plugin/{PLUGIN_ID}/recipes",
            json={
                "name": "plan",
                "request": {"model": "nai4", "prompt": "a tree", "seed": 42},
                "inputs": {"image": asset.id},
                "seed_policy": "fixed",
            },
        )
        self.assertEqual(created.status_code, 200, created.text)
        response = await self.http.get(self.path("export"), params={"sections": SECTIONS})
        self.assertEqual(response.status_code, 200, response.text)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            document = json.loads(archive.read("creation.json"))
        self.assertEqual(document["version"], 2)
        sections = document["sections"]
        self.assertEqual(set(sections), {"assets", "recipes", "presets", "settings", "connections"})
        self.assertEqual(sections["settings"]["access"]["default_family"], "nai4")
        self.assertEqual(len(sections["presets"]), 1)
        self.assertEqual(sections["presets"][0]["kind"], "presets")
        self.assertEqual(len(sections["connections"]), 1)
        for record in sections["connections"]:
            self.assertNotIn("keys", record)
            self.assertNotIn("proxy", record)
        result = await self.http.post(
            self.path("import"),
            content=response.content,
            headers={"Content-Type": "application/zip"},
        )
        self.assertEqual(result.status_code, 200, result.text)
        body = result.json()
        self.assertEqual(body["version"], 2)
        self.assertNotIn("pending_settings", body)
        self.assertNotIn("pending_connections", body)
        self.assertEqual(body["presets"]["skipped"], len(sections["presets"]))
        self.assertEqual(body["presets"]["added"], 0)
        self.assertEqual(body["applied"]["applied"], True)
        self.assertIn("revision", body["applied"])
        self.plugin = self.manager.plugin_instances[PLUGIN_ID]
        self.assertEqual(self.plugin.asset_service.page_assets(caller)["total"], 2)

    async def test_stale_config_keeps_backup_settings_and_connections_away(self):
        before = dict(self.plugin.plugin_cfg)
        result = BackupImportResult(
            outcome=ImportOutcome((), ()),
            pending_settings={
                "access": {
                    "default_family": "nai5",
                    "mode": "public",
                    "allowlist": [],
                    "auto_fragments": True,
                    "result_prompt": "",
                    "extra_image_tools": False,
                    "enhance": False,
                }
            },
            pending_connections=(
                {
                    "name": "backup-relay",
                    "protocol": "native",
                    "address": "https://backup.example/native",
                    "priority": 1,
                },
            ),
        )
        applied = await self.plugin.apply_backup_pending(result, "outdated-revision")
        self.assertEqual(applied["applied"], False)
        self.assertIn("其他窗口", applied["message"])
        self.assertEqual(revision(self.plugin.plugin_cfg), revision(before))
        names = [item["name"] for item in load_connections(self.plugin.plugin_cfg["connection"])]
        self.assertNotIn("backup-relay", names)

    async def test_fresh_config_applies_settings_and_merges_connections(self):
        caller = self.plugin.invocations.web_caller()
        pending = self.plugin.plugin_cfg["connection"]
        result = BackupImportResult(
            outcome=ImportOutcome((), ()),
            pending_settings=None,
            pending_connections=(
                {
                    "name": "backup-relay",
                    "protocol": "native",
                    "address": "https://backup.example/native",
                    "priority": 1,
                },
            ),
        )
        applied = await self.plugin.apply_backup_pending(result, revision(self.plugin.plugin_cfg))
        self.assertEqual(applied["applied"], True)
        merged = load_connections(self.plugin.plugin_cfg["connection"])
        added = [item for item in merged if item["name"] == "backup-relay"]
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["keys"], [])
        self.assertEqual(added[0]["base_url"], "https://backup.example/native")
        self.assertEqual(len(merged), len(load_connections(pending)) + 1)
        self.assertEqual(self.plugin.asset_service.page_assets(caller)["total"], 0)


if __name__ == "__main__":
    unittest.main()
