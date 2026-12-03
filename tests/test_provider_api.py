"""HTTP contracts for provider health, probing/reset, and breaker routing."""

import tempfile
import time
import unittest
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from core.plugin import PluginContext, PluginManager
from fastapi import FastAPI
from kira_plugin_nai_studio.core.client import ImageClient
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.providers import Health, dump_chain, dump_connections
from kira_plugin_nai_studio.main import PLUGIN_ID

ROOT = Path(__file__).resolve().parents[1]
URL = "https://example.com/v1"
SECOND = "https://second.example/v1"
REQUEST = ImageRequest("nai-diffusion-4-5-full", "a tree", width=512, height=512)


def connection(identifier="relay", url=URL, key="key", protocol="openai", name=None, stream=False):
    return {
        "id": identifier,
        "name": name if name is not None else identifier,
        "protocol": protocol,
        "base_url": url,
        "keys": [key],
        "stream": stream,
    }


def connection_config(entries, chain=None, **extra):
    data = {
        "connections": dump_connections(entries),
        "chain": dump_chain(chain or [], entries),
    }
    data.update(extra)
    return data


def state(**values):
    data = {
        "attempts": 0,
        "successes": 0,
        "consecutive": 0,
        "cooling_until": 0.0,
        "last_at": 0.0,
        "last_error": "",
        "latency": [],
    }
    data.update(values)
    return data


class Store:
    """In-memory stand-in for the repository health ledger."""

    def __init__(self, data=None):
        self.data = dict(data or {})
        self.saved = []

    def provider_stats(self):
        return self.data

    def save_provider_stat(self, identifier, value):
        self.saved.append(identifier)
        self.data[identifier] = value

    def clear_provider_stat(self, identifier):
        self.data.pop(identifier, None)

    def clear_provider_stats(self):
        self.data.clear()


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_cooling_connection_is_skipped_without_an_attempt(self):
        cooling = state(consecutive=5, cooling_until=time.time() + 60)
        store = Store({"a": cooling})
        client = ImageClient(
            connection_config([connection("a"), connection("b", url=SECOND)]),
            Health(store),
        )
        client.generate_once = AsyncMock(return_value=b"png")

        self.assertEqual(await client.generate(REQUEST), b"png")

        client.generate_once.assert_awaited_once()
        self.assertEqual(client.generate_once.await_args.args[2], "b")
        self.assertEqual(store.saved, ["b"])
        self.assertEqual(store.data["a"]["consecutive"], 5)

    async def test_every_connection_cooling_still_draws_a_picture(self):
        store = Store(
            {
                "a": state(consecutive=4, cooling_until=time.time() + 60),
                "b": state(consecutive=4, cooling_until=time.time() + 60),
            }
        )
        client = ImageClient(
            connection_config([connection("a"), connection("b", url=SECOND)]),
            Health(store),
        )
        client.generate_once = AsyncMock(return_value=b"png")

        # 全部冷却只说明这几家最近都不稳，不是拒绝出图：仍按原顺序兜底。
        self.assertEqual(await client.generate(REQUEST), b"png")
        client.generate_once.assert_awaited_once()
        self.assertEqual(client.generate_once.await_args.args[2], "a")
        self.assertEqual(store.saved, ["a"])

    async def test_probe_failure_skips_the_relay_and_records_it(self):
        client = ImageClient(
            connection_config(
                [connection("a"), connection("b", url=SECOND)], probe_relays=True
            )
        )
        client.probe = AsyncMock(side_effect=[False, True])

        ready = await client.route()

        self.assertEqual([item[0] for item in ready], ["b"])
        self.assertEqual(client.probe.await_count, 2)
        entry = client.health.entry("a")
        self.assertEqual(entry["consecutive"], 1)
        self.assertEqual(entry["last_error"], "探活失败")


class ProviderApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        import core.plugin.manager as module

        self.patcher = patch.object(module, "PLUGIN_CONFIG_DIR", Path(self.tmp.name) / "config")
        self.patcher.start()
        self.data_patcher = patch(
            "core.plugin.plugin_context.get_data_path",
            return_value=Path(self.tmp.name) / "hostdata",
        )
        self.data_patcher.start()
        values = {field.name: None for field in fields(PluginContext) if field.init}
        values["config"] = SimpleNamespace(
            get_config=lambda key, default=None: default, get=lambda key, default=None: default
        )
        ctx = PluginContext(**values)
        self.manager = PluginManager(ctx)
        ctx.plugin_mgr = self.manager
        self.app = FastAPI()
        self.app.state.access_token = "test-access"
        self.manager.set_web_app(self.app)
        self.assertEqual(
            await self.manager.load_plugin_from_dir(ROOT, auto_install=False), PLUGIN_ID
        )
        self.plugin = self.manager.plugin_instances[PLUGIN_ID]
        await self.plugin.worker.close()
        from webui.utils import _access_token_fingerprint, _create_jwt_token

        self.token = _create_jwt_token(
            {"sub": "admin", "tv": _access_token_fingerprint("test-access")}
        )
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )
        self.base = f"/api/plugin/{PLUGIN_ID}"

    async def asyncTearDown(self):
        await self.http.aclose()
        await self.manager.terminate(PLUGIN_ID)
        self.patcher.stop()
        self.data_patcher.stop()
        self.tmp.cleanup()

    def auth(self):
        self.http.cookies.set("kira_token", self.token)

    async def test_providers_require_auth_and_report_empty_health(self):
        self.assertEqual((await self.http.get(f"{self.base}/providers")).status_code, 401)
        self.auth()
        response = await self.http.get(f"{self.base}/providers")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIsInstance(body["now"], float)
        self.assertEqual(body["health"], {})

    async def test_providers_reflect_a_saved_stat(self):
        self.plugin.repo.save_provider_stat(
            "fair", state(consecutive=2, last_error="HTTP 500")
        )
        self.auth()
        body = (await self.http.get(f"{self.base}/providers")).json()
        self.assertEqual(body["health"]["fair"]["consecutive"], 2)
        self.assertEqual(body["health"]["fair"]["last_error"], "HTTP 500")

    async def test_reset_clears_one_connection_then_all(self):
        self.plugin.repo.save_provider_stat("fair", state(consecutive=3))
        self.plugin.repo.save_provider_stat("backup", state(consecutive=1))
        self.auth()

        response = await self.http.post(f"{self.base}/providers/reset", json={"id": "fair"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"ok": True})
        self.assertEqual(list(self.plugin.repo.provider_stats()), ["backup"])

        response = await self.http.post(f"{self.base}/providers/reset", json={"id": ""})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.plugin.repo.provider_stats(), {})

    async def test_saving_config_forgets_changed_and_removed_connections(self):
        self.auth()
        data = (await self.http.get(f"{self.base}/config")).json()
        data["config"]["connection"]["connections"] = dump_connections(
            [connection("fair"), connection("backup")]
        )
        data["config"]["connection"]["chain"] = "[]"
        first = await self.http.put(
            f"{self.base}/config",
            json={"revision": data["revision"], "config": data["config"]},
        )
        self.assertEqual(first.status_code, 200, first.text)

        current = self.manager.plugin_instances[PLUGIN_ID]
        repo = current.repo
        repo.save_provider_stat("fair", state(consecutive=2, cooling_until=time.time() + 60))
        repo.save_provider_stat("backup", state(consecutive=1))

        latest = first.json()
        latest["config"]["connection"]["connections"] = dump_connections(
            [connection("fair", key="rotated"), connection("extra")]
        )
        second = await self.http.put(
            f"{self.base}/config",
            json={"revision": latest["revision"], "config": latest["config"]},
        )
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(repo.provider_stats(), {})

    async def test_the_probe_endpoint_is_gone(self):
        self.auth()
        response = await self.http.post(f"{self.base}/providers/test", json={"id": "fair"})
        self.assertEqual(response.status_code, 404, response.text)

    async def test_config_save_is_refused_while_a_task_runs(self):
        self.auth()
        data = (await self.http.get(f"{self.base}/config")).json()
        with patch.object(self.plugin.worker, "tasks", {"job": object()}):
            refused = await self.http.put(
                f"{self.base}/config",
                json={"revision": data["revision"], "config": data["config"]},
            )
            self.assertEqual(refused.status_code, 409, refused.text)
            self.assertIn("仍有绘图任务运行", refused.json()["detail"])

            allowed = await self.http.put(
                f"{self.base}/config",
                json={
                    "revision": data["revision"],
                    "config": data["config"],
                    "allow_reload": True,
                },
            )
        self.assertEqual(allowed.status_code, 200, allowed.text)
