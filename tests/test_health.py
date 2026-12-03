"""Telemetry contracts: one health record per attempt, retry and fallback."""

import asyncio
import base64
import io
import json
import time
import unittest
import zipfile
from unittest import mock

from aiohttp import web
from kira_plugin_nai_studio.core import client as client_module
from kira_plugin_nai_studio.core import providers
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.providers import Health
from PIL import Image as PILImage

V45 = "nai-diffusion-4-5-full"


def picture(size=(64, 64)) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", size, "#228866").save(buffer, "PNG")
    return buffer.getvalue()


PNG = picture()


def zipped(*entries) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, blob in entries:
            archive.writestr(name, blob)
    return buffer.getvalue()


def connection(identifier, url, key="key", name=None, protocol="native", keys=None, proxy=""):
    if url and protocol in {"openai", "native"} and not url.rstrip("/").endswith(("/v1", "/native", "/ai")):
        url = url.rstrip("/") + ("/v1" if protocol == "openai" else "/native")
    data = {
        "id": identifier,
        "name": identifier if name is None else name,
        "protocol": protocol,
        "base_url": url,
        "stream": False,
        "proxy": proxy,
    }
    data["keys"] = [key] if keys is None else list(keys)
    return data


def config(*entries, **extra):
    return {
        "connections": json.dumps(list(entries), ensure_ascii=False),
        "chain": "[]",
        "breaker_cooldown": 0,
        **extra,
    }


class Recorder:
    """Store stub that keeps provider rows in memory."""

    def __init__(self):
        self.rows = {}

    def provider_stats(self):
        return {key: dict(row) for key, row in self.rows.items()}

    def save_provider_stat(self, identifier, row):
        self.rows[identifier] = dict(row)

    def clear_provider_stat(self, identifier):
        self.rows.pop(identifier, None)

    def clear_provider_stats(self):
        self.rows.clear()


class Broken:
    """Store stub whose every call fails."""

    def provider_stats(self):
        raise RuntimeError("cache is gone")

    def save_provider_stat(self, identifier, row):
        raise RuntimeError("cache is gone")

    def clear_provider_stat(self, identifier):
        raise RuntimeError("cache is gone")

    def clear_provider_stats(self):
        raise RuntimeError("cache is gone")


class ServerCase(unittest.IsolatedAsyncioTestCase):
    """Local endpoint whose answers the test decides per request."""

    async def asyncSetUp(self):
        self.requests = []
        self.reply = lambda request: web.Response(status=200, body=zipped(("a.png", PNG)))

        async def handler(request):
            self.requests.append(
                {
                    "path": request.path,
                    "key": request.headers.get("Authorization", ""),
                    "body": await request.read(),
                }
            )
            answer = self.reply(request)
            if asyncio.iscoroutine(answer):
                answer = await answer
            return answer

        app = web.Application()
        app.router.add_post("/{tail:.*}", handler)
        # A short shutdown budget keeps a deliberately stalled handler from
        # holding up teardown; aiohttp cancels it once the budget runs out.
        self.runner = web.AppRunner(app, shutdown_timeout=0.2)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"

    async def asyncTearDown(self):
        await self.runner.cleanup()

    def client(self, *entries, **extra):
        found = entries or (connection("relay", self.base_url, "key"),)
        return ImageClient(config(*found, **extra))


class AttemptTests(ServerCase):
    async def test_success_records_one_attempt(self):
        client = self.client()
        await client.generate(ImageRequest(V45, "a cat", seed=5))
        entry = client.health.snapshot()["relay"]
        self.assertEqual((entry["attempts"], entry["successes"]), (1, 1))
        self.assertEqual(entry["rate"], 1.0)
        self.assertEqual(len(entry["latency"]), 1)
        self.assertGreaterEqual(entry["latency"][0], 0.0)
        self.assertEqual(entry["last_error"], "")
        self.assertEqual(entry["consecutive"], 0)

    async def test_retries_are_counted_individually(self):
        failures = {"left": 2}

        def reply(request):
            if failures["left"]:
                failures["left"] -= 1
                return web.Response(status=429, body=b'{"message": "rate limited"}')
            return web.Response(status=200, body=zipped(("a.png", PNG)))

        self.reply = reply
        client = self.client()
        await client.generate(ImageRequest(V45, "a cat", seed=5))
        entry = client.health.snapshot()["relay"]
        self.assertEqual((entry["attempts"], entry["successes"]), (3, 1))
        self.assertEqual(entry["rate"], 0.3333)
        self.assertEqual(len(entry["latency"]), 3)
        # The retry succeeded, so the breaker must see a healthy connection.
        self.assertEqual(entry["consecutive"], 0)
        self.assertEqual(entry["last_error"], "")

    async def test_unknown_failure_counts_one_attempt_per_explicit_request(self):
        self.reply = lambda request: web.Response(status=500, body=b'{"message": "upstream"}')
        client = self.client()
        with self.assertRaises(RemoteError) as caught:
            await client.generate(ImageRequest(V45, "a cat"))
        self.assertIn("HTTP 500", str(caught.exception))
        self.assertFalse(caught.exception.unaccepted)
        entry = client.health.snapshot()["relay"]
        self.assertEqual((entry["attempts"], entry["successes"]), (1, 0))
        self.assertEqual(entry["rate"], 0.0)
        # 未知结果只记实际一次请求；后面的再次调用是用户另一次主动操作。
        self.assertEqual(entry["consecutive"], 1)
        self.assertIn("HTTP 500", entry["last_error"])
        self.assertEqual(len(entry["latency"]), 1)
        with self.assertRaises(RemoteError):
            await client.generate(ImageRequest(V45, "a cat"))
        self.assertEqual(client.health.snapshot()["relay"]["consecutive"], 2)
        self.assertEqual(len(self.requests), 2)

    async def test_a_rejected_picture_counts_as_one_exhausted_attempt(self):
        # The endpoint answered 200, so the hop was healthy; the body was not a
        # picture, which is a different failure and must be recorded once.
        self.reply = lambda request: web.Response(status=200, body=b'{"nope": true}')
        client = self.client()
        with self.assertRaises(RemoteError) as caught:
            await client.generate(ImageRequest(V45, "a cat"))
        self.assertIn("不是图片", str(caught.exception))
        entry = client.health.snapshot()["relay"]
        self.assertEqual((entry["attempts"], entry["successes"]), (1, 0))
        self.assertIn("不是图片", entry["last_error"])

    async def test_fallback_hops_are_counted_separately(self):
        def reply(request):
            if request.headers.get("Authorization") == "Bearer bad":
                return web.Response(status=429, body=b'{"message": "rate limited"}')
            return web.Response(status=200, body=zipped(("a.png", PNG)))

        self.reply = reply
        client = self.client(
            connection("first", self.base_url, "bad"),
            connection("second", self.base_url, "good"),
        )
        data, provider, fallback, seed = await client.generate(
            ImageRequest(V45, "a cat", seed=9)
        )
        self.assertTrue(data)
        self.assertEqual((provider, fallback, seed), ("second", "first", 9))
        snapshot = client.health.snapshot()
        self.assertEqual((snapshot["first"]["attempts"], snapshot["first"]["successes"]), (3, 0))
        self.assertEqual((snapshot["second"]["attempts"], snapshot["second"]["successes"]), (1, 1))
        self.assertEqual(snapshot["first"]["rate"], 0.0)
        self.assertEqual(snapshot["second"]["rate"], 1.0)

    async def test_attempts_are_persisted_through_the_store(self):
        store = Recorder()
        client = self.client()
        client.bind_health(store)
        await client.generate(ImageRequest(V45, "a cat", seed=1))
        row = store.rows["relay"]
        self.assertEqual((row["attempts"], row["successes"]), (1, 1))
        # The derived rate is presentation only and stays out of the cache.
        self.assertNotIn("rate", row)

    async def test_a_broken_store_does_not_break_generation(self):
        client = self.client()
        client.bind_health(Broken())
        data, provider, fallback, seed = await client.generate(
            ImageRequest(V45, "a cat", seed=2)
        )
        self.assertTrue(data)
        self.assertEqual(provider, "relay")
        entry = client.health.snapshot()["relay"]
        self.assertEqual((entry["attempts"], entry["successes"]), (1, 1))


class GatewayFallbackTests(ServerCase):
    """网关自己出错（502/503/504）就换下一家；熔断只影响先试谁。"""

    async def test_a_gateway_502_falls_to_the_next_connection(self):
        def reply(request):
            if request.headers.get("Authorization") == "Bearer first":
                return web.Response(status=502, body=b"<html>502 Bad Gateway</html>")
            return web.Response(status=200, body=zipped(("a.png", PNG)))

        self.reply = reply
        client = self.client(
            connection("first", self.base_url, "first"),
            connection("second", self.base_url, "second"),
        )
        data, provider, fallback, seed = await client.generate(
            ImageRequest(V45, "a cat", seed=4)
        )
        self.assertTrue(data.startswith(b"\x89PNG"))
        self.assertEqual((provider, fallback, seed), ("second", "first", 4))
        snapshot = client.health.snapshot()
        self.assertEqual((snapshot["first"]["attempts"], snapshot["first"]["successes"]), (1, 0))
        self.assertIn("HTTP 502", snapshot["first"]["last_error"])
        self.assertEqual((snapshot["second"]["attempts"], snapshot["second"]["successes"]), (1, 1))
        self.assertEqual(len(self.requests), 2)

    async def test_every_gateway_502_is_tried_once_and_named(self):
        self.reply = lambda request: web.Response(status=502, body=b"<html>502</html>")
        client = self.client(
            connection("first", self.base_url, "first"),
            connection("second", self.base_url, "second"),
        )
        with self.assertRaises(RemoteError) as caught:
            await client.generate(ImageRequest(V45, "a cat", seed=4))
        self.assertIn("2 个接口都没有成功", str(caught.exception))
        self.assertEqual(
            (caught.exception.provider, caught.exception.fallback_from),
            ("second", "first"),
        )
        self.assertEqual(len(self.requests), 2)
        snapshot = client.health.snapshot()
        self.assertEqual((snapshot["first"]["attempts"], snapshot["second"]["attempts"]), (1, 1))
        self.assertEqual((snapshot["first"]["successes"], snapshot["second"]["successes"]), (0, 0))

    async def test_a_gateway_503_also_falls_over_on_the_picture_tools(self):
        def reply(request):
            if request.headers.get("Authorization") == "Bearer first":
                return web.Response(status=503, body=b"<html>503</html>")
            return web.Response(status=200, body=zipped(("big.png", picture((128, 128)))))

        self.reply = reply
        client = self.client(
            connection("first", self.base_url, "first"),
            connection("second", self.base_url, "second"),
        )
        result = await client.upscale(PNG, 64, 64)
        self.assertEqual(PILImage.open(io.BytesIO(result)).size, (128, 128))
        self.assertEqual(len(self.requests), 2)
        snapshot = client.health.snapshot()
        self.assertEqual((snapshot["first"]["attempts"], snapshot["first"]["successes"]), (1, 0))
        self.assertEqual((snapshot["second"]["attempts"], snapshot["second"]["successes"]), (1, 1))

    async def test_a_cooling_connection_is_tried_after_the_healthy_one(self):
        self.reply = lambda request: web.Response(status=200, body=zipped(("a.png", PNG)))
        client = self.client(
            connection("first", self.base_url, "first"),
            connection("second", self.base_url, "second"),
            breaker_cooldown=120,
        )
        for _ in range(3):
            client.health.record("first", False, error="HTTP 502")
        self.assertFalse(client.health.available("first"))
        entries = await client.route()
        self.assertEqual([entry[0] for entry in entries], ["second", "first"])
        _, provider, _, _ = await client.generate(ImageRequest(V45, "a cat", seed=3))
        self.assertEqual(provider, "second")

    async def test_generation_still_runs_when_every_connection_is_cooling(self):
        self.reply = lambda request: web.Response(status=200, body=zipped(("a.png", PNG)))
        client = self.client(
            connection("first", self.base_url, "first"),
            connection("second", self.base_url, "second"),
            breaker_cooldown=120,
        )
        for name in ("first", "second"):
            for _ in range(3):
                client.health.record(name, False, error="HTTP 502")
            self.assertFalse(client.health.available(name))
        data, provider, _fallback, _seed = await client.generate(
            ImageRequest(V45, "a cat", seed=3)
        )
        self.assertTrue(data.startswith(b"\x89PNG"))
        # 全部冷却时仍然按原顺序轮流出图，不再抛「都在熔断冷却中」。
        self.assertEqual(provider, "first")


class EncodingTests(ServerCase):
    async def test_a_successful_encoding_counts_as_a_success(self):
        self.reply = lambda request: web.Response(status=200, body=base64.b64encode(PNG))
        client = self.client()
        encoded = await client.encode_vibe(PNG, ImageRequest(V45, "a cat"))
        self.assertEqual(encoded, base64.b64encode(PNG).decode())
        entry = client.health.snapshot()["relay"]
        self.assertEqual((entry["attempts"], entry["successes"]), (1, 1))


class VibeProtocolTests(ServerCase):
    async def test_openai_connections_are_skipped_without_a_request(self):
        client = self.client(connection("relay", self.base_url, "key", protocol="openai"))
        with self.assertRaises(RemoteError) as caught:
            await client.encode_vibe(PNG, ImageRequest(V45, "a cat"))
        self.assertIn("当前连接不支持风格参考编码", str(caught.exception))
        self.assertEqual(self.requests, [])
        # An unsupported wire format is not a failed provider attempt.
        self.assertEqual(client.health.snapshot(), {})

    async def test_a_novelai_connection_still_serves_after_an_openai_skip(self):
        self.reply = lambda request: web.Response(status=200, body=base64.b64encode(PNG))
        client = self.client(
            connection("relay", self.base_url, "openai", protocol="openai"),
            connection("official", self.base_url, "official"),
        )
        encoded = await client.encode_vibe(PNG, ImageRequest(V45, "a cat"))
        self.assertEqual(encoded, base64.b64encode(PNG).decode())
        self.assertEqual([item["key"] for item in self.requests], ["Bearer official"])


class VibeTimeoutTests(ServerCase):
    """A relay without a vibe encoder must not hold the job for minutes."""

    async def asyncSetUp(self):
        await super().asyncSetUp()

        async def reply(request):
            # 当前 native 地址带 /native 前缀，编码请求不能误走普通生成应答。
            if request.path != "/native/ai/encode-vibe":
                return web.Response(status=200, body=zipped(("a.png", PNG)))
            if request.headers.get("Authorization") == "Bearer stalls":
                await asyncio.sleep(30)
                return web.Response(status=200, body=b"too late")
            return web.Response(status=404, body=b'{"message": "no such route"}')

        self.reply = reply

    async def test_a_stalled_encoder_is_abandoned_and_a_missing_one_is_skipped(self):
        client = self.client(
            connection("stalls", self.base_url, "stalls", name="小安"),
            connection("missing", self.base_url, "missing"),
            vibe_timeout=0.5,
        )
        request = ImageRequest(V45, "a cat", vibe=True, seed=7)
        started = time.monotonic()
        with self.assertRaises(RemoteError) as caught:
            await client.generate(request, reference=PNG)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 5.0)
        message = str(caught.exception)
        self.assertIn("风格参考没有编码成功", message)
        # The user reads the display name; the internal id stays in the log.
        self.assertIn("小安", message)
        self.assertNotIn("stalls", message)
        # A connection without a name still falls back to its id.
        self.assertIn("missing", message)
        snapshot = client.health.snapshot()
        self.assertEqual((snapshot["stalls"]["attempts"], snapshot["stalls"]["successes"]), (1, 0))
        self.assertEqual((snapshot["missing"]["attempts"], snapshot["missing"]["successes"]), (1, 0))
        # The reference could not be encoded, so no generation request may go
        # out at all; the user gets one error instead of three slow timeouts.
        self.assertEqual({item["path"] for item in self.requests}, {"/native/ai/encode-vibe"})
        # The 404 provider is remembered for the process: the next attempt only
        # pays the stall once and never retries the provider without the route.
        self.requests.clear()
        started = time.monotonic()
        with self.assertRaises(RemoteError):
            await client.generate(request, reference=PNG)
        self.assertLess(time.monotonic() - started, 3.0)
        self.assertEqual([item["key"] for item in self.requests], ["Bearer stalls"])

    async def test_a_missing_encoder_fails_fast_without_retries(self):
        client = self.client(connection("missing", self.base_url, "missing"), vibe_timeout=5)
        started = time.monotonic()
        with self.assertRaises(RemoteError) as caught:
            await client.encode_vibe(PNG, ImageRequest(V45, "a cat"))
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertIn("风格参考没有编码成功", str(caught.exception))
        self.assertIn("接口地址不对或没有这个接口", str(caught.exception))
        self.assertEqual(caught.exception.status, 404)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(client.health.snapshot()["missing"]["attempts"], 1)

    async def test_every_missing_encoder_is_named_in_the_error(self):
        client = self.client(
            connection("alpha", self.base_url, "alpha", name="主力"),
            connection("beta", self.base_url, "beta", name=""),
        )
        with self.assertRaises(RemoteError) as caught:
            await client.encode_vibe(PNG, ImageRequest(V45, "a cat"))
        message = str(caught.exception)
        self.assertIn("主力 接口地址不对或没有这个接口", message)
        # The display name replaces the id in text the user and the model read.
        self.assertNotIn("alpha", message)
        self.assertIn("beta 接口地址不对或没有这个接口", message)


class VibeTimeoutConfigTests(unittest.TestCase):
    def test_the_budget_is_short_and_bounded(self):
        self.assertEqual(ImageClient({}).vibe_timeout(), 20.0)
        self.assertEqual(ImageClient({"vibe_timeout": 5}).vibe_timeout(), 5.0)
        self.assertEqual(ImageClient({"vibe_timeout": 0}).vibe_timeout(), 0.1)
        self.assertEqual(ImageClient({"vibe_timeout": 10_000}).vibe_timeout(), 120.0)
        self.assertEqual(ImageClient({"vibe_timeout": "fast"}).vibe_timeout(), 20.0)


class HealthTests(unittest.TestCase):
    def test_rate_is_derived_and_never_stored(self):
        health = Health()
        health.record("a", True, elapsed=12)
        health.record("a", False, elapsed=40, error="boom")
        item = health.snapshot()["a"]
        self.assertEqual(item["rate"], 0.5)
        self.assertEqual(item["latency"], [12.0, 40.0])
        self.assertNotIn("rate", health._data["a"])

    def test_an_unused_connection_reports_a_zero_rate(self):
        health = Health()
        health.record("a", True)
        self.assertEqual(health.snapshot()["a"]["rate"], 1.0)
        self.assertEqual(health.snapshot().get("b", {}).get("rate", 0.0), 0.0)

    def test_corrupt_rows_are_repaired_in_memory(self):
        class Store:
            def provider_stats(self):
                return {
                    "a": {
                        "attempts": "many",
                        "successes": None,
                        "latency": "nope",
                        "cooling_until": "later",
                    }
                }

        health = Health(store=Store())
        self.assertEqual(health.snapshot()["a"]["rate"], 0.0)
        row = health.record("a", True, elapsed=5)
        self.assertEqual((row["attempts"], row["successes"]), (1, 1))
        self.assertEqual(row["latency"], [5.0])
        self.assertEqual(health.cooling("a"), 0.0)

    def test_record_never_raises_when_the_store_breaks(self):
        health = Health(store=Broken())
        row = health.record("a", False, elapsed=3, error="boom")
        self.assertEqual(row["attempts"], 1)
        self.assertEqual(health.snapshot()["a"]["last_error"], "boom")

    def test_record_swallows_even_a_bad_identifier(self):
        self.assertIsNone(Health().record([], True))

    def test_a_store_attached_later_still_loads_its_ledger(self):
        """The page may ask for stats before the data dir is known."""
        health = Health()
        self.assertEqual(health.snapshot(), {})
        store = Recorder()
        store.save_provider_stat("a", {"attempts": 4, "successes": 3, "latency": [10.0]})
        health.store = store
        self.assertEqual(health.snapshot()["a"]["attempts"], 4)
        self.assertEqual(health.snapshot()["a"]["successes"], 3)
        health.record("a", True, elapsed=4)
        self.assertEqual(store.rows["a"]["attempts"], 5)


class KeyRotationTests(ServerCase):
    """Several keys on one connection: rotation, handover and cooldowns."""

    @staticmethod
    def keys_sent(requests):
        return [item["key"] for item in requests]

    async def test_two_keys_rotate_across_requests(self):
        client = self.client(connection("relay", self.base_url, keys=["k1", "k2"]))
        await client.generate(ImageRequest(V45, "a cat", seed=5))
        await client.generate(ImageRequest(V45, "a cat", seed=6))
        self.assertEqual(self.keys_sent(self.requests), ["Bearer k1", "Bearer k2"])
        # Two keys are still one connection in the ledger.
        self.assertEqual(client.health.snapshot()["relay"]["attempts"], 2)

    async def test_a_rejected_key_hands_over_inside_the_same_request(self):
        store = Recorder()
        client = self.client(connection("relay", self.base_url, keys=["bad", "good"]))
        client.bind_health(store)

        def reply(request):
            if request.headers.get("Authorization") == "Bearer bad":
                return web.Response(status=401, body=b"{}")
            return web.Response(status=200, body=zipped(("a.png", PNG)))

        self.reply = reply
        data, provider, fallback, seed = await client.generate(
            ImageRequest(V45, "a cat", seed=5)
        )
        self.assertEqual((provider, fallback, seed), ("relay", None, 5))
        self.assertTrue(data.startswith(b"\x89PNG"))
        self.assertEqual(self.keys_sent(self.requests), ["Bearer bad", "Bearer good"])
        cooled = providers.key_fingerprint("bad")
        self.assertEqual(set(store.rows["relay"]["key_cooling"]), {cooled})
        self.assertGreater(store.rows["relay"]["key_cooling"][cooled], time.time())

    async def test_a_cooling_key_returns_after_ten_minutes(self):
        client = self.client(connection("relay", self.base_url, keys=["bad", "good"]))

        def reply(request):
            if request.headers.get("Authorization") == "Bearer bad":
                return web.Response(status=401, body=b"{}")
            return web.Response(status=200, body=zipped(("a.png", PNG)))

        self.reply = reply
        await client.generate(ImageRequest(V45, "a cat", seed=5))
        self.assertEqual(client.connections()[0][3], ["good"])
        with mock.patch(
            "kira_plugin_nai_studio.core.providers.time.time",
            return_value=time.time() + 601,
        ):
            self.assertEqual(client.connections()[0][3], ["bad", "good"])

    async def test_a_single_key_that_got_a_401_is_still_tried_next_time(self):
        client = self.client(connection("relay", self.base_url, keys=["only"]))
        self.reply = lambda request: web.Response(status=401, body=b"{}")
        with self.assertRaises(RemoteError):
            await client.generate(ImageRequest(V45, "a cat", seed=5))
        # 冷却只决定先试谁：唯一的密钥在冷却里也照样再问一遍，绝不因此
        # 回一句「请稍后再试」——那等于这一单一定没有图。
        with self.assertRaises(RemoteError):
            await client.generate(ImageRequest(V45, "a cat", seed=6))
        self.assertEqual(len(self.requests), 2)

    async def test_a_connection_with_every_key_cooling_falls_to_the_next(self):
        store = Recorder()
        client = self.client(
            connection("first", self.base_url, keys=["b1", "b2"]),
            connection("second", self.base_url, keys=["ok"]),
        )
        client.bind_health(store)

        def reply(request):
            if request.headers.get("Authorization") in {"Bearer b1", "Bearer b2"}:
                return web.Response(status=401, body=b"{}")
            return web.Response(status=200, body=zipped(("a.png", PNG)))

        self.reply = reply
        _, provider, fallback, _ = await client.generate(ImageRequest(V45, "a cat", seed=7))
        self.assertEqual((provider, fallback), ("second", "first"))
        self.assertEqual(
            self.keys_sent(self.requests), ["Bearer b1", "Bearer b2", "Bearer ok"]
        )
        self.assertEqual(
            set(store.rows["first"]["key_cooling"]),
            {providers.key_fingerprint("b1"), providers.key_fingerprint("b2")},
        )
        # Once every key is benched the connection leaves the route entirely.
        self.requests.clear()
        _, provider, fallback, _ = await client.generate(ImageRequest(V45, "a cat", seed=8))
        self.assertEqual((provider, fallback), ("second", None))
        self.assertEqual(self.keys_sent(self.requests), ["Bearer ok"])


class FakeBody:
    """Minimal ``response.content`` for :func:`read_response`."""

    def __init__(self, body):
        self.body = body

    async def iter_chunked(self, size):
        yield self.body


class FakeResponse:
    """Async context manager standing in for an aiohttp response."""

    def __init__(self, status=200, body=b"{}"):
        self.status = status
        self.headers = {}
        self.content = FakeBody(body)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


class FakeSession:
    """Async context manager recording every request it is asked to send."""

    def __init__(self, status=200):
        self.status = status
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return FakeResponse(status=self.status)


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    """The connection proxy has to reach every outbound request."""

    def client(self, proxy, protocol="native", **extra):
        entry = connection(
            "relay",
            "https://api.example.com",
            keys=["k"],
            protocol=protocol,
            proxy=proxy,
        )
        return ImageClient(config(entry, **extra))

    def patched(self, session):
        return mock.patch.object(
            client_module.aiohttp, "ClientSession", lambda **kwargs: session
        )

    async def test_post_once_sends_the_proxy(self):
        client = self.client("http://127.0.0.1:7890")
        session = FakeSession()
        with self.patched(session):
            body = await client.post_once(
                "relay", "https://api.example.com", "k", "/v1/images/generations", {}
            )
        self.assertEqual(body, b"{}")
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(session.calls[0]["proxy"], "http://127.0.0.1:7890")
        self.assertEqual(session.calls[0]["headers"]["Authorization"], "Bearer k")

    async def test_an_empty_proxy_means_a_direct_call(self):
        client = self.client("")
        session = FakeSession()
        with self.patched(session):
            await client.post_once(
                "relay", "https://api.example.com", "k", "/v1/images/generations", {}
            )
        self.assertIsNone(session.calls[0]["proxy"])

    async def test_probe_sends_the_proxy(self):
        client = self.client("http://127.0.0.1:7890")
        session = FakeSession()
        with self.patched(session):
            self.assertTrue(
                await client.probe(
                    "https://api.example.com", "k", "openai", "http://127.0.0.1:7890"
                )
            )
        self.assertEqual(session.calls[0]["proxy"], "http://127.0.0.1:7890")

    async def test_probe_without_a_proxy_sends_none(self):
        client = self.client("")
        session = FakeSession()
        with self.patched(session):
            self.assertTrue(await client.probe("https://api.example.com", "k"))
        self.assertIsNone(session.calls[0]["proxy"])

    async def test_route_probes_through_the_connection_proxy(self):
        client = self.client("http://127.0.0.1:7890", protocol="openai", probe_relays=True)
        session = FakeSession()
        with self.patched(session):
            ready = await client.route()
        self.assertEqual([item[0] for item in ready], ["relay"])
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(session.calls[0]["proxy"], "http://127.0.0.1:7890")
