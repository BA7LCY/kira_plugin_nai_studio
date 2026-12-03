"""密钥冷却必须来自实际鉴权证据，不能由403兜底文案推断。"""

import unittest
from unittest.mock import patch

from kira_plugin_nai_studio.core import client as transport
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError, error_hint
from kira_plugin_nai_studio.core.domain import ImageRequest
from test_image_hardening import PNG, Response, Wire, config


class CoolingEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = ImageClient(config())

    async def test_generic_forbidden_does_not_invent_a_key_or_quota_reason(self):
        for body in (b"", b"unknown", b'{"message":"endpoint disabled"}',
                     b'{"error":"model_not_found"}'):
            with self.subTest(body=body):
                hint = error_hint(403, body)
                self.assertNotIn("密钥", hint)
                self.assertNotIn("额度", hint)
                with patch.object(self.client.health, "cool_key") as cooled:
                    self.assertFalse(self.client.cool_key("first", "synthetic-one", RemoteError(hint, status=403)))
                    cooled.assert_not_called()

    async def test_generic_401_keeps_the_existing_authentication_guard(self):
        hint = error_hint(401, b"")
        with patch.object(self.client.health, "cool_key") as cooled:
            self.assertTrue(self.client.cool_key("first", "synthetic-one", RemoteError(hint, status=401)))
            cooled.assert_called_once()

    async def test_explicit_invalid_api_key_on_403_can_still_cool(self):
        hint = error_hint(403, b'{"error":"invalid_api_key"}')
        with patch.object(self.client.health, "cool_key") as cooled:
            self.assertTrue(self.client.cool_key("first", "synthetic-one", RemoteError(hint, status=403)))
            cooled.assert_called_once()

    async def test_non_key_403_moves_connection_without_poisoning_both_keys(self):
        wire = Wire([Response(status=403, body=b'{"message":"endpoint disabled"}'), Response(body=PNG)])
        with patch.object(transport.aiohttp, "ClientSession", wire.session), \
                patch.object(self.client.health, "cool_key") as cooled:
            result = await self.client.generate(ImageRequest(model="nai-diffusion-4-5-full", prompt="scene", seed=456))
        self.assertEqual(result[1], "second")
        self.assertEqual(len(wire.calls), 2)
        cooled.assert_not_called()

    async def test_unknown_post_result_still_does_not_advance_to_another_key(self):
        # 结果不明（读超时）不在同一家换密钥重发：这张可能已经出图计费。
        # 换家换的是另一条连接，不是同一家的第二个密钥。
        wire = Wire([Response(error=TimeoutError("read timed out")), Response(body=PNG)])
        with patch.object(transport.aiohttp, "ClientSession", wire.session), \
                patch.object(self.client.health, "cool_key") as cooled:
            result = await self.client.generate(
                ImageRequest(model="nai-diffusion-4-5-full", prompt="scene", seed=456)
            )
        self.assertEqual((result[1], result[2]), ("second", "first"))
        self.assertEqual(len(wire.calls), 2)
        cooled.assert_not_called()
