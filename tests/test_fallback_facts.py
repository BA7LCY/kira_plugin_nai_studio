"""兜底按事实判断：这一家没有交出能用的图，就换下一家，不看响应码。"""

import io
import json
import unittest
import zipfile
from unittest.mock import AsyncMock, patch

from kira_plugin_nai_studio.core import client as transport
from kira_plugin_nai_studio.core import providers
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError
from kira_plugin_nai_studio.core.domain import ImageRequest
from PIL import Image

MODEL = "nai-diffusion-4-5-full"


def picture(size=(64, 64)):
    output = io.BytesIO()
    Image.new("RGB", size, "#235577").save(output, "PNG")
    return output.getvalue()


PNG = picture()
BIGGER = picture((128, 128))


def zipped(*entries):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in entries:
            archive.writestr(name, value)
    return output.getvalue()


def config(*names, keys=None):
    connections = [
        {
            "id": name,
            "name": name,
            "protocol": "native",
            "base_url": "https://synthetic.example/native",
            "keys": list(keys or ["synthetic-" + name]),
        }
        for name in names
    ]
    return {"connections": json.dumps(connections), "chain": "[]", "breaker_cooldown": 0}


class Response:
    def __init__(self, status=200, body=PNG):
        self.status, self.body = status, body
        self.headers = {"X-Request-Id": "synthetic-request"}
        self.content = self

    async def iter_chunked(self, size):
        for offset in range(0, len(self.body), size):
            yield self.body[offset:offset + size]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


class Wire:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def session(self, **_):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    def post(self, endpoint, **options):
        self.calls.append((endpoint, options))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


class PictureToolTestCase(unittest.IsolatedAsyncioTestCase):
    """两个本地连接，第一个回的 200 里没有能用的图。"""

    async def attempt(self, answers, call):
        client = ImageClient(config("first", "second"))
        wire = Wire(answers)
        with patch.object(transport.aiohttp, "ClientSession", wire.session), patch.object(
            transport.asyncio, "sleep", new=AsyncMock()
        ):
            try:
                return client, wire, await call(client)
            except RemoteError as failure:
                return client, wire, failure


class UpscaleFailoverTests(PictureToolTestCase):
    async def test_a_200_without_a_picture_moves_to_the_next_connection(self):
        client, wire, result = await self.attempt(
            [Response(body=b"{}"), Response(body=BIGGER)],
            lambda tool: tool.upscale(PNG, 64, 64),
        )
        self.assertEqual(result, BIGGER)
        self.assertEqual(len(wire.calls), 2)
        snapshot = client.health.snapshot()
        self.assertEqual((snapshot["first"]["attempts"], snapshot["first"]["successes"]), (1, 0))
        self.assertEqual(snapshot["second"]["successes"], 1)

    async def test_a_result_that_did_not_grow_moves_to_the_next_connection(self):
        client, wire, result = await self.attempt(
            [Response(body=PNG), Response(body=BIGGER)],
            lambda tool: tool.upscale(PNG, 64, 64),
        )
        self.assertEqual(result, BIGGER)
        self.assertEqual(len(wire.calls), 2)

    async def test_every_connection_is_named_when_none_of_them_grows(self):
        _client, wire, failure = await self.attempt(
            [Response(body=PNG), Response(body=PNG)],
            lambda tool: tool.upscale(PNG, 64, 64),
        )
        self.assertIsInstance(failure, RemoteError)
        message = str(failure)
        self.assertEqual(len(wire.calls), 2)
        self.assertIn("2 个接口都没有成功", message)
        self.assertIn("first", message)
        self.assertIn("second", message)
        self.assertIn("没有比原图大", message)


class PictureToolFailoverTests(PictureToolTestCase):
    async def test_a_200_without_a_picture_moves_to_the_next_connection(self):
        client, wire, result = await self.attempt(
            [Response(body=b"{}"), Response(body=PNG)],
            lambda tool: tool.augment(PNG, 64, 64, "colorize"),
        )
        self.assertEqual(result, [PNG])
        self.assertEqual(len(wire.calls), 2)
        snapshot = client.health.snapshot()
        self.assertEqual((snapshot["first"]["attempts"], snapshot["first"]["successes"]), (1, 0))

    async def test_every_connection_is_named_when_none_of_them_answers(self):
        _client, wire, failure = await self.attempt(
            [Response(body=b"{}"), Response(body=b"{}")],
            lambda tool: tool.augment(PNG, 64, 64, "colorize"),
        )
        self.assertIsInstance(failure, RemoteError)
        self.assertEqual(len(wire.calls), 2)
        self.assertIn("2 个接口都没有成功", str(failure))


class GenerationFactTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_last_connection_also_leaves_a_note(self):
        client = ImageClient(config("first", "second"))
        client.generate_once = AsyncMock(side_effect=RemoteError("图片接口 HTTP 502", 502))
        notes = []
        with self.assertRaises(RemoteError) as raised:
            await client.generate(ImageRequest(MODEL, "a cat", seed=5), None, notes)
        self.assertIn("2 个接口都没有成功", str(raised.exception))
        self.assertEqual(len(notes), 2)
        self.assertIn("first", notes[0])
        self.assertIn("换下一家", notes[0])
        self.assertIn("second", notes[1])
        self.assertIn("没有别的接口", notes[1])

    async def test_cooled_keys_are_still_tried(self):
        client = ImageClient(config("relay"))
        for name, _protocol, _url, keys, _proxy in client.connections():
            for key in keys:
                client.health.cool_key(name, providers.key_fingerprint(key))
        self.assertEqual(client.connections(), [])
        self.assertEqual([entry[0] for entry in await client.route()], ["relay"])
        client.generate_once = AsyncMock(return_value=(PNG, "relay", None, 5))
        data, provider, fallback, seed = await client.generate(
            ImageRequest(MODEL, "a cat", seed=5)
        )
        self.assertEqual((data, provider, fallback, seed), (PNG, "relay", None, 5))

    async def test_a_cooled_key_is_tried_after_the_healthy_ones(self):
        client = ImageClient(config("relay", keys=["a", "b"]))
        client.health.cool_key("relay", providers.key_fingerprint("a"))
        entry = client.connections(include_cooling=True)[0]
        self.assertEqual(entry[3], ["b", "a"])
