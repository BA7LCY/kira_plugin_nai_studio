"""上游回显的密钥不能进日志、任务备注和健康账本。"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from kira_plugin_nai_studio.core import client as transport
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError, error_hint, redact
from kira_plugin_nai_studio.core.domain import ImageRequest
from test_image_hardening import Response, Wire

# 故意不带 sk- 之类的前缀：发布扫描会把形似真钥的常量当成泄漏。
KEY = "synthetic-credential-9f8e7d6c"


def keyed_config():
    connections = [{
        "id": "first", "name": "first", "protocol": "native",
        "base_url": "https://synthetic.example/native", "keys": [KEY],
    }]
    return {"connections": json.dumps(connections), "chain": "[]", "breaker_cooldown": 0}


class RedactTests(unittest.TestCase):
    def test_the_key_this_request_used_is_removed(self):
        self.assertEqual(
            redact(f"invalid credential {KEY}", (KEY,)),
            "invalid credential [已隐藏]",
        )

    def test_common_credential_shapes_are_masked(self):
        text = (
            "Authorization: Bearer sk-abc123secret, "
            '\"api_key\": \"sk-json-99112233\", cookie=session=deadbeef'
        )
        masked = redact(text)
        for secret in ("sk-abc123secret", "sk-json-99112233", "deadbeef"):
            self.assertNotIn(secret, masked)
        self.assertIn("Bearer [已隐藏]", masked)

    def test_ordinary_reasons_stay_readable(self):
        for text in (
            "HTTP 401，密钥或额度问题",
            "接口余额不足",
            "HTTP 502，网关超时或上游不可用",
            "模型名不被这个接口支持",
        ):
            with self.subTest(text=text):
                self.assertEqual(redact(text), text)

    def test_very_short_strings_are_not_mistaken_for_secrets(self):
        self.assertEqual(redact("abc abc", ("abc",)), "abc abc")

    def test_bytes_are_accepted(self):
        self.assertEqual(redact(KEY.encode(), (KEY,)), "[已隐藏]")


class HintTests(unittest.TestCase):
    def test_plain_text_hint_is_redacted(self):
        hint = error_hint(502, f"502: UPSTREAM {KEY} FAILED".encode(), (KEY,))
        self.assertNotIn(KEY, hint)
        self.assertIn("[已隐藏]", hint)

    def test_json_hint_never_carries_the_key(self):
        body = json.dumps(
            {"error": {"code": "GATEWAY_REJECTED", "message": f"credential {KEY} refused"}}
        ).encode()
        self.assertNotIn(KEY, error_hint(400, body, (KEY,)))


class ResponseRedactionTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_response_is_logged_and_raised_without_the_key(self):
        client = ImageClient(keyed_config())
        wire = Wire([Response(status=401, body=f"401: credential {KEY} was rejected".encode())])
        with patch.object(transport.aiohttp, "ClientSession", wire.session), \
                patch.object(transport, "logger") as logged:
            with self.assertRaises(RemoteError) as caught:
                await client.post_once(
                    "first", "https://synthetic.example/native", KEY,
                    "/ai/generate-image", {"input": "x"},
                )
        exc = caught.exception
        self.assertNotIn(KEY, str(exc))
        self.assertNotIn(KEY, exc.hint or "")
        self.assertNotIn(KEY, repr(logged.mock_calls))

    async def test_two_hundred_that_is_not_a_picture_does_not_log_the_key(self):
        client = ImageClient(keyed_config())
        body = json.dumps({"error": f"gateway page echoing {KEY}"}).encode()
        wire = Wire([Response(status=200, body=body)])
        with patch.object(transport.aiohttp, "ClientSession", wire.session), \
                patch.object(transport, "logger") as logged:
            with self.assertRaises(RemoteError) as caught:
                await client.generate(
                    ImageRequest(model="nai-diffusion-4-5-full", prompt="scene", seed=456)
                )
        self.assertNotIn(KEY, str(caught.exception))
        self.assertNotIn(KEY, repr(logged.mock_calls))


class BackupPresetsRevisionTests(unittest.TestCase):
    def port(self, document):
        seen = {}

        def save_presets(revision, payload):
            seen.update(revision=revision, payload=payload)
            return payload

        port = __import__("kira_plugin_nai_studio.main", fromlist=["_BackupPresets"])._BackupPresets(
            SimpleNamespace(save_presets=save_presets)
        )
        port.save(document)
        return seen

    def test_broken_revision_reads_as_a_sentence(self):
        for broken in ({"revision": "oops"}, {"revision": None}, {"revision": []}):
            with self.subTest(document=broken):
                with self.assertRaises(ValueError) as caught:
                    self.port(broken)
                self.assertIn("修订号", str(caught.exception))

    def test_missing_revision_keeps_the_old_zero(self):
        # 备份档案上一向可以不带修订号；这里只挡「有值但不是数字」。
        for empty in ({}, None):
            with self.subTest(document=empty):
                self.assertEqual(self.port(empty)["revision"], 0)

    def test_valid_revision_still_passes_through(self):
        seen = self.port({"revision": "12", "entries": []})
        self.assertEqual(seen["revision"], 12)
        self.assertEqual(seen["payload"], {"revision": "12", "entries": []})
