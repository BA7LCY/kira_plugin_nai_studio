"""Tests for upstream request_id passthrough in HTTP errors and task state."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from aiohttp import web
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError, request_id_from
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.worker import Worker
from multidict import CIMultiDict

PNG = (
    b"\x89PNG\r\n\x1a\n"
    + b"0" * 32
    + b"IEND\xaeB`\x82"
)


class RequestIdExtractionTests(unittest.TestCase):
    """request_id_from reads headers first, then a top-level body key."""

    class FakeResponse:
        def __init__(self, headers):
            self.headers = headers

    def header_response(self, **headers):
        return self.FakeResponse(CIMultiDict(headers))

    def test_body_error_json_carries_request_id(self):
        body = b'{"error":{"message":"bad"},"request_id":"req-123"}'
        response = self.header_response()
        self.assertEqual(request_id_from(response, body), "req-123")

    def test_header_wins_over_body(self):
        body = b'{"error":{"message":"bad"},"request_id":"req-body"}'
        response = self.header_response(**{"X-Request-Id": "req-header"})
        self.assertEqual(request_id_from(response, body), "req-header")

    def test_x_request_id_header_is_case_insensitive(self):
        response = self.header_response(**{"x-request-id": "abc"})
        self.assertEqual(request_id_from(response), "abc")

    def test_x_requestid_variant(self):
        response = self.header_response(**{"X-Requestid": "req-xr"})
        self.assertEqual(request_id_from(response), "req-xr")

    def test_request_id_header(self):
        response = self.header_response(**{"request_id": "req-h"})
        self.assertEqual(request_id_from(response), "req-h")

    def test_camel_case_body_key(self):
        body = b'{"error":{"message":"bad"},"requestId":"req-camel"}'
        self.assertEqual(request_id_from(self.header_response(), body), "req-camel")

    def test_no_request_id_yields_none(self):
        body = b'{"error":{"message":"bad"}}'
        self.assertIsNone(request_id_from(self.header_response(), body))

    def test_nested_business_id_is_not_request_id(self):
        body = b'{"error":{"id":42},"data":{"id":"business-1"}}'
        self.assertIsNone(request_id_from(self.header_response(), body))

    def test_non_string_body_request_id_is_ignored(self):
        body = b'{"error":{"message":"bad"},"request_id":123}'
        self.assertIsNone(request_id_from(self.header_response(), body))

    def test_invalid_json_body_yields_none(self):
        self.assertIsNone(request_id_from(self.header_response(), b"not json"))


class TransportRequestIdTests(unittest.IsolatedAsyncioTestCase):
    """End-to-end: a relay error response surfaces its request_id on RemoteError."""

    async def asyncSetUp(self):
        self.body = b"{}"
        self.status = 200
        self.headers = {}
        self.calls = []

        async def handler(request):
            self.calls.append(await request.json())
            return web.Response(body=self.body, status=self.status, headers=self.headers)

        app = web.Application()
        app.router.add_post("/v1/images/generations", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.client = ImageClient(
            {
                "connections": json.dumps(
                    [
                        {
                            "id": "relay",
                            "name": "中转接口",
                            "protocol": "openai",
                            "base_url": f"http://127.0.0.1:{port}/v1",
                            "keys": ["fake-test-key"],
                            "stream": False,
                        }
                    ],
                    ensure_ascii=False,
                ),
                "chain": "[]",
            }
        )
        self.runner = runner

    async def asyncTearDown(self):
        await self.runner.cleanup()

    async def test_error_body_request_id_reaches_remote_error(self):
        self.status = 502
        self.body = b'{"error":{"message":"bad upstream"},"request_id":"req-123"}'
        with self.assertRaises(RemoteError) as raised:
            await self.client.generate(ImageRequest("nai-diffusion-5-full", "a tree"))
        self.assertEqual(raised.exception.request_id, "req-123")
        # 502 结果未知，不重发；实际一次响应仍保留上游请求编号。
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(raised.exception.unaccepted)
        self.assertIn("req-123", str(raised.exception))
        self.assertIn("req-123", raised.exception.hint)

    async def test_response_header_request_id_reaches_remote_error(self):
        self.status = 502
        self.body = b'{"error":{"message":"bad upstream"}}'
        self.headers = {"X-Request-Id": "req-hdr"}
        with self.assertRaises(RemoteError) as raised:
            await self.client.generate(ImageRequest("nai-diffusion-5-full", "a tree"))
        self.assertEqual(raised.exception.request_id, "req-hdr")
        self.assertIn("req-hdr", str(raised.exception))

    async def test_no_request_id_leaves_remote_error_none(self):
        self.status = 502
        self.body = b'{"error":{"message":"bad upstream"}}'
        with self.assertRaises(RemoteError) as raised:
            await self.client.generate(ImageRequest("nai-diffusion-5-full", "a tree"))
        self.assertIsNone(raised.exception.request_id)
        self.assertNotIn("request_id=", str(raised.exception))


class WorkerRequestIdTests(unittest.IsolatedAsyncioTestCase):
    """worker.run stores the request_id on the task data when present."""

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repository(Path(self.tmp.name))

        async def execute(job):
            raise RemoteError("图片接口 HTTP 500", 500, request_id="req-w-1")

        self.worker = Worker(self.repo, {"workers": 1, "per_user": 2, "capacity": 2}, execute, AsyncMock())

    async def asyncTearDown(self):
        await self.worker.close()
        self.tmp.cleanup()

    async def test_failure_records_request_id_in_task_data(self):
        identity = self.worker.submit(
            [{"owner": "one", "request": {}, "batch": "batch"}]
        )[0]
        await asyncio.gather(*list(self.worker.tasks.values()))
        job = self.repo.job(identity, "one")
        self.assertEqual(job["state"], "failed")
        self.assertEqual(job["request_id"], "req-w-1")

    async def test_failure_without_request_id_omits_field(self):
        async def execute(job):
            raise RemoteError("图片接口 HTTP 500", 500)

        self.worker.execute = execute
        identity = self.worker.submit(
            [{"owner": "one", "request": {}, "batch": "batch"}]
        )[0]
        await asyncio.gather(*list(self.worker.tasks.values()))
        job = self.repo.job(identity, "one")
        self.assertEqual(job["state"], "failed")
        self.assertNotIn("request_id", job)


if __name__ == "__main__":
    unittest.main()
