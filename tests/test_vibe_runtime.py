"""实际编码管线的归属、换线、重试与生命周期回归。"""

import ast
import asyncio
import base64
import io
import tempfile
import tokenize
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError
from kira_plugin_nai_studio.core.domain import DirectorReference, ImageRequest
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.vibe_cache import VibeEncodingCache, make_vibe_cache_key
from kira_plugin_nai_studio.tests import test_studio as fixtures
from kira_plugin_nai_studio.tests.test_health import PNG, V45, ServerCase, config, connection
from PIL import Image


def test_added_runtime_method_comments_describe_only_functional_boundaries():
    scopes = {
        "client.py": {"bind_vibe_cache", "_validate_cache_owner", "_encode_vibe_at", "encode_vibe", "vibe_refs", "generate_on"},
        "main.py": {"_bind_vibe_cache", "_cache_error"},
    }
    for filename, names in scopes.items():
        text = fixtures.source(filename).read_text(encoding="utf-8")
        methods = [node for node in ast.walk(ast.parse(text))
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
        assert {node.name for node in methods} == names
        comments = [ast.get_docstring(node) for node in methods if ast.get_docstring(node)]
        comments += [token.string for token in tokenize.generate_tokens(io.StringIO(text).readline)
                     if token.type == tokenize.COMMENT and any(node.lineno <= token.start[0] <= node.end_lineno for node in methods)]
        for comment in comments:
            assert any("\u4e00" <= char <= "\u9fff" for char in comment), (filename, comment)
            assert not any(word in comment.casefold() for word in ("参考", "借鉴", "模仿", "wof", "kira", "astrbot")), (filename, comment)


class EncodingRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repository(Path(self.tmp.name))
        self.store = AssetRepository(self.repo.connect)
        self.cache = VibeEncodingCache(self.store)
        self.client = ImageClient(config(connection("first", "https://relay.example/native", protocol="native")))
        self.client.bind_vibe_cache(self.cache)
        self.client.post_once = AsyncMock(return_value=b"encoded-pixels")
        self.request = ImageRequest(V45, "a tree", vibe=True, seed=77)

    async def asyncTearDown(self):
        await self.cache.close()
        self.tmp.cleanup()

    def key(self, owner="alice", **changes):
        values = dict(owner=owner, data=PNG, model=V45, information_extracted=0.7,
                      protocol="native", base_url="https://relay.example/native", provider_id="first")
        values.update(changes)
        return make_vibe_cache_key(**values)

    async def test_actual_encoder_caches_success_but_not_strength(self):
        first = await self.client.encode_vibe(PNG, self.request, cache_owner="alice")
        second = await self.client.encode_vibe(PNG, replace(self.request, vibe_strength=0.9), cache_owner="alice")
        self.assertEqual(first, second)
        self.assertEqual(self.client.post_once.await_count, 1)
        self.assertEqual(self.store.get_encoding(self.key()), first)
        self.assertEqual(self.client.health.snapshot()["first"]["attempts"], 1)

    async def test_users_models_and_information_do_not_share_encodings(self):
        for owner, request in (("alice", self.request), ("bob", self.request),
                               ("alice", replace(self.request, model="nai-diffusion-4-5-curated")),
                               ("alice", replace(self.request, vibe_info=0.9))):
            await self.client.encode_vibe(PNG, request, cache_owner=owner)
        self.assertEqual(self.client.post_once.await_count, 4)

    async def test_connection_address_and_identity_change_the_actual_scope(self):
        await self.client.encode_vibe(PNG, self.request, cache_owner="alice")
        for identity, address in (("first", "https://other.example/native"),
                                  ("second", "https://relay.example/native")):
            self.client.config = config(connection(identity, address, protocol="native"))
            await self.client.encode_vibe(PNG, self.request, cache_owner="alice")
        # 换回原来那条连接（编号、地址、协议都和第一次一样）时命中缓存。
        self.client.config = config(connection("first", "https://relay.example/native", protocol="native"))
        self.assertEqual(self.client.connections()[0][1], "native")
        await self.client.encode_vibe(PNG, self.request, cache_owner="alice")
        self.assertEqual(self.client.post_once.await_count, 3)

    async def test_no_owner_retains_uncached_calls_and_invalid_owner_is_rejected(self):
        await self.client.encode_vibe(PNG, self.request)
        await self.client.encode_vibe(PNG, self.request)
        self.assertEqual(self.client.post_once.await_count, 2)
        for owner in ([], None, "a" * 129, "alice\0bob"):
            with self.subTest(owner=owner), self.assertRaises(ValueError):
                await self.client.encode_vibe(PNG, self.request, cache_owner=owner)
        self.assertEqual(self.client.post_once.await_count, 2)

    async def test_empty_answer_is_not_cached_or_marked_successful(self):
        self.client.post_once.side_effect = [b"", b"usable-encoding"]
        with self.assertRaises(RemoteError):
            await self.client.encode_vibe(PNG, self.request, cache_owner="alice")
        self.assertIsNone(self.store.get_encoding(self.key()))
        self.assertEqual(self.client.health.snapshot()["first"]["successes"], 0)
        result = await self.client.encode_vibe(PNG, self.request, cache_owner="alice")
        self.assertEqual(result, self.store.get_encoding(self.key()))
        self.assertEqual(self.client.post_once.await_count, 2)

    async def test_raw_jpeg_is_preserved_and_only_the_upload_is_normalized(self):
        stream = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(stream, "JPEG")
        original = stream.getvalue()
        for _ in range(2):
            await self.client.encode_vibe(original, self.request, cache_owner="alice")
        uploaded = self.client.post_once.await_args.kwargs["files"][0]
        self.assertEqual(uploaded[2], "image/png")
        self.assertTrue(uploaded[3].startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(original.startswith(b"\xff\xd8\xff"))
        self.assertEqual(self.client.post_once.await_count, 1)
        self.assertIsNotNone(self.store.get_encoding(self.key(data=original)))
        self.assertIsNone(self.store.get_encoding(self.key(data=uploaded[3])))

    async def test_persisted_encoding_survives_a_new_client_and_cache(self):
        first = await self.client.encode_vibe(PNG, self.request, cache_owner="alice")
        await self.cache.close()
        self.cache = VibeEncodingCache(AssetRepository(self.repo.connect))
        self.client = ImageClient(self.client.config)
        self.client.bind_vibe_cache(self.cache)
        self.client.post_once = AsyncMock(side_effect=AssertionError("unexpected request"))
        self.assertEqual(await self.client.encode_vibe(PNG, self.request, cache_owner="alice"), first)
        self.client.post_once.assert_not_awaited()

    async def test_rejected_key_uses_a_sibling_without_poisoning_the_cache(self):
        self.client.config = config(connection("first", "https://relay.example/native", protocol="native", keys=["bad", "good"]))
        self.client.post_once.side_effect = [RemoteError("unauthorized", 401), b"usable-encoding"]
        result = await self.client.encode_vibe(PNG, self.request, cache_owner="alice")
        self.assertEqual(self.client.post_once.await_count, 2)
        self.assertEqual(await self.client.encode_vibe(PNG, self.request, cache_owner="alice"), result)
        self.assertEqual(self.client.post_once.await_count, 2)

    async def test_a_generation_fallback_gets_its_own_encoding_and_keeps_the_seed(self):
        self.client.config = config(connection("first", "https://relay.example/native", protocol="native"),
                                    connection("second", "https://next.example/native", protocol="native"), breaker_threshold=99)
        encodes, generations = [], []

        async def encode(name, *_args, **_kwargs):
            encodes.append(name)
            return f"{name}-encoding".encode()

        async def generate(request, reference, name, base_url, key, fallback, protocol, **kwargs):
            generations.append((name, request.seed, tuple(kwargs["vibes"])))
            if name == "first":
                raise RemoteError("generation endpoint missing", 404)
            return PNG, name, fallback, request.seed

        self.client.post_once.side_effect = encode
        self.client.generate_once = generate
        for _ in range(2):
            result = await self.client.generate(self.request, vibe_image=PNG, cache_owner="alice")
            self.assertEqual(result[1:], ("second", "first", 77))
        self.assertEqual(encodes, ["first", "second"])
        self.assertEqual([row[1] for row in generations], [77] * 4)
        for name, _, vibes in generations:
            self.assertEqual(vibes, (base64.b64encode(f"{name}-encoding".encode()).decode(),))

    async def test_an_unavailable_encoder_cannot_generate_without_the_picture(self):
        self.client.config = config(connection("first", "https://relay.example/native", protocol="native"),
                                    connection("second", "https://next.example/native", protocol="native"))

        async def encode(name, *_args, **_kwargs):
            if name == "first":
                raise RemoteError("missing encoder", 404)
            return b"usable-encoding"

        self.client.post_once.side_effect = encode
        self.client.generate_once = AsyncMock(return_value=(PNG, "second", "first", 77))
        await self.client.generate(self.request, vibe_image=PNG, cache_owner="alice")
        self.assertEqual(self.client.generate_once.await_count, 1)
        self.assertEqual(self.client.generate_once.await_args.args[2], "second")
        self.assertIsNone(self.store.get_encoding(self.key()))
        self.assertIsNotNone(self.store.get_encoding(self.key(provider_id="second", base_url="https://next.example/native")))

    async def test_multiple_pictures_keep_their_order_and_are_cached_separately(self):
        other = PNG + b"tail"
        self.client.generate_once = AsyncMock(return_value=(PNG, "first", None, 77))
        self.client.post_once.side_effect = [b"first-picture", b"second-picture"]
        for _ in range(2):
            await self.client.generate(self.request, vibe_image=(PNG, other), cache_owner="alice")
        self.assertEqual(self.client.post_once.await_count, 2)
        self.assertEqual(self.client.generate_once.await_args.kwargs["vibes"],
                         [base64.b64encode(value).decode() for value in (b"first-picture", b"second-picture")])

    async def test_precise_images_and_masks_do_not_start_unused_encodings(self):
        self.client.generate_once = AsyncMock(return_value=(PNG, "first", None, 77))
        await self.client.generate(replace(self.request, director=(DirectorReference("person"),)),
                                   director_images=(PNG,), vibe_image=PNG, cache_owner="alice")
        await self.client.generate(self.request, mask=PNG, vibe_image=PNG, cache_owner="alice")
        self.client.post_once.assert_not_awaited()

    async def test_concurrent_encoder_waiters_share_one_request(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def encode(*_args, **_kwargs):
            started.set()
            await release.wait()
            return b"usable-encoding"

        self.client.post_once.side_effect = encode
        first = asyncio.create_task(self.client.encode_vibe(PNG, self.request, cache_owner="alice"))
        await asyncio.wait_for(started.wait(), 5)
        others = [asyncio.create_task(self.client.encode_vibe(PNG, self.request, cache_owner="alice")) for _ in range(6)]
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        release.set()
        results = await asyncio.gather(*others)
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(self.client.post_once.await_count, 1)

    async def test_encoder_key_exhaustion_does_not_repeat_the_outer_generation_ring(self):
        self.client.config = config(connection("first", "https://relay.example/native", protocol="native", keys=["one", "two", "three"]))
        self.client.post_once.side_effect = RemoteError("unauthorized", 401)
        self.client.generate_once = AsyncMock(side_effect=AssertionError("unexpected generation"))
        with self.assertRaises(RemoteError):
            await self.client.generate(self.request, vibe_image=PNG, cache_owner="alice")
        self.assertEqual(self.client.post_once.await_count, 3)
        self.client.generate_once.assert_not_awaited()

    async def test_bad_picture_input_is_rejected_without_a_request(self):
        for data in (None, "picture", [], b"", b"a" * (24 * 1024 * 1024 + 1)):
            with self.subTest(kind=type(data).__name__), self.assertRaises(ValueError):
                await self.client.encode_vibe(data, self.request, cache_owner="alice")
        self.client.post_once.assert_not_awaited()

    async def test_generation_skips_a_key_cooled_while_waiting_for_encoding(self):
        self.client.config = config(connection("first", "https://relay.example/native", protocol="native", keys=["one", "two"]))

        async def cached(key, encode):
            self.client.cool_key("first", "one", RemoteError("unauthorized", 401))
            return "known-encoding"

        self.client.bind_vibe_cache(Mock(get_or_encode=AsyncMock(side_effect=cached)))
        self.client.generate_once = AsyncMock(return_value=(PNG, "first", None, 77))
        await self.client.generate(self.request, vibe_image=PNG, cache_owner="alice")
        self.assertEqual(self.client.generate_once.await_args.args[4], "two")
        self.assertEqual(self.client.generate_once.await_count, 1)
        self.client.post_once.assert_not_awaited()

    async def test_key_cooled_during_encoding_remains_a_fallback(self):
        self.client.config = config(connection("first", "https://relay.example/native", protocol="native", keys=["one", "two"]))

        async def cached(key, encode):
            self.client.cool_key("first", "one", RemoteError("unauthorized", 401))
            return "known-encoding"

        encode_cache = AsyncMock(side_effect=cached)
        self.client.bind_vibe_cache(Mock(get_or_encode=encode_cache))
        self.client.generate_once = AsyncMock(
            side_effect=[RemoteError("unauthorized", 401), (PNG, "first", None, 77)]
        )
        await self.client.generate(self.request, vibe_image=PNG, cache_owner="alice")
        encode_cache.assert_awaited_once()
        attempts = self.client.generate_once.await_args_list
        self.assertEqual([attempt.args[4] for attempt in attempts], ["two", "one"])
        self.assertEqual(attempts[0].kwargs["vibes"], attempts[1].kwargs["vibes"])
        self.client.post_once.assert_not_awaited()

    async def test_generation_auth_retry_reuses_encoding_on_the_next_key(self):
        self.client.config = config(connection("first", "https://relay.example/native", protocol="native", keys=["one", "two"]))
        self.client.generate_once = AsyncMock(side_effect=[RemoteError("unauthorized", 401), (PNG, "first", None, 77)])
        await self.client.generate(self.request, vibe_image=PNG, cache_owner="alice")
        self.assertEqual(self.client.post_once.await_count, 1)
        self.assertEqual(self.client.generate_once.await_count, 2)
        attempts = self.client.generate_once.await_args_list
        self.assertNotEqual(attempts[0].args[4], attempts[1].args[4])
        self.assertEqual(attempts[0].kwargs["vibes"], attempts[1].kwargs["vibes"])
        self.assertEqual(attempts[0].args[0].seed, attempts[1].args[0].seed)

    async def test_scoped_fallback_is_connection_specific_without_persistent_cache(self):
        self.client.bind_vibe_cache(None)
        self.client.config = config(connection("first", "https://relay.example/native", protocol="native"),
                                    connection("second", "https://other.example/native", protocol="native"))
        self.client.post_once.side_effect = [b"first-encoding", b"second-encoding"]
        self.client.generate_once = AsyncMock(side_effect=[RemoteError("generation endpoint missing", 404), (PNG, "second", "first", 77)])
        await self.client.generate(self.request, vibe_image=PNG, cache_owner="alice")
        attempts = self.client.generate_once.await_args_list
        self.assertNotEqual(attempts[0].kwargs["vibes"], attempts[1].kwargs["vibes"])
        self.assertEqual(self.client.post_once.await_count, 2)

    async def test_missing_style_picture_or_unsupported_model_cannot_generate(self):
        self.client.generate_once = AsyncMock(side_effect=AssertionError("unexpected generation"))
        for request, picture in ((self.request, None), (replace(self.request, model="nai5"), PNG)):
            with self.subTest(model=request.model, picture=picture is not None), self.assertRaises(RemoteError):
                await self.client.generate(request, vibe_image=picture, cache_owner="alice")
        self.client.post_once.assert_not_awaited()
        self.client.generate_once.assert_not_awaited()

    async def test_shared_encoder_failures_are_copied_before_returning_to_each_job(self):
        failure = RemoteError("upstream unavailable", 500)
        failure.recorded = True
        self.client.bind_vibe_cache(Mock(get_or_encode=AsyncMock(side_effect=failure)))
        errors = []
        for _ in range(2):
            try:
                await self.client._encode_vibe_at(PNG, self.request, self.client.connections()[0], cache_owner="alice")
            except RemoteError as error:
                errors.append(error)
        self.assertEqual(len(errors), 2)
        self.assertIsNot(errors[0], errors[1])
        errors[0].args = ("changed by one job",)
        self.assertEqual(str(errors[1]), "upstream unavailable")
        self.assertTrue(errors[1].recorded)
        self.client.post_once.assert_not_awaited()

    async def test_unsupported_protocol_cannot_read_cache_or_send_generation(self):
        self.client.config = config(connection("first", "https://relay.example/v1", protocol="openai"))
        self.client.generate_once = AsyncMock(side_effect=AssertionError("unexpected generation"))
        with self.assertRaises(RemoteError):
            await self.client.generate(self.request, vibe_image=PNG, cache_owner="alice")
        self.client.post_once.assert_not_awaited()
        self.client.generate_once.assert_not_awaited()
        self.assertEqual(self.client.health.snapshot(), {})

    async def test_store_failure_still_returns_a_valid_current_encoding(self):
        await self.cache.close()
        failures = []
        self.cache = VibeEncodingCache(Mock(get_encoding=Mock(side_effect=RuntimeError("private details")),
                                            put_encoding=Mock(side_effect=RuntimeError("private details"))),
                                       on_error=lambda error: failures.append(type(error).__name__))
        self.client.bind_vibe_cache(self.cache)
        result = await self.client.encode_vibe(PNG, self.request, cache_owner="alice")
        self.assertEqual(result, base64.b64encode(b"encoded-pixels").decode())
        self.assertTrue(failures)
        self.assertEqual(set(failures), {"RuntimeError"})


class EncodingLoopbackTests(ServerCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repository(Path(self.tmp.name))
        self.cache = VibeEncodingCache(AssetRepository(self.repo.connect))

    async def asyncTearDown(self):
        await self.cache.close()
        await super().asyncTearDown()
        self.tmp.cleanup()

    async def test_real_multipart_encoder_is_called_once_for_two_generations(self):
        def reply(request):
            if request.path.endswith("encode-vibe"):
                return web.Response(body=b"binary-encoding")
            return web.Response(body=PNG)

        self.reply = reply
        client = self.client()
        client.bind_vibe_cache(self.cache)
        request = ImageRequest(V45, "a tree", vibe=True, seed=7)
        for _ in range(2):
            await client.generate(request, vibe_image=PNG, cache_owner="alice")
        # 连接的地址带着 /native 前缀，两项请求都落在它下面。
        self.assertEqual([item["path"] for item in self.requests].count("/native/ai/encode-vibe"), 1)
        self.assertEqual([item["path"] for item in self.requests].count("/native/ai/generate-image"), 2)
        self.assertEqual(client.health.snapshot()["relay"]["attempts"], 3)


class EncodingLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fixture = fixtures.PluginTests()
        await self.fixture.asyncSetUp()
        self.plugin = self.fixture.plugin

    async def asyncTearDown(self):
        await self.fixture.asyncTearDown()

    async def test_startup_assembles_factories_and_unload_revokes_the_cache(self):
        self.assertIs(self.plugin.client._vibe_cache, self.plugin.vibe_cache)
        self.assertIs(self.plugin.asset_service.store, self.plugin.asset_store)
        previous = self.plugin.vibe_cache
        await self.plugin.terminate()
        self.assertTrue(previous._closed)
        self.assertIsNone(self.plugin.client._vibe_cache)
        await self.plugin.initialize()
        self.assertIsNot(self.plugin.vibe_cache, previous)
        self.assertIs(self.plugin.client._vibe_cache, self.plugin.vibe_cache)

    async def test_failed_registration_closes_resources_and_can_restart(self):
        await self.plugin.terminate()
        with patch.object(self.plugin, "register_global_tools", side_effect=ValueError("registration failed")):
            with self.assertRaises(ValueError):
                await self.plugin.initialize()
        self.assertTrue(self.plugin.worker.closed)
        self.assertTrue(self.plugin.vibe_cache._closed)
        self.assertIsNone(self.plugin.client._vibe_cache)
        await self.plugin.initialize()
        self.assertFalse(self.plugin.vibe_cache._closed)

    async def test_failed_startup_cleanup_also_closes_cache_binding(self):
        await self.plugin.terminate()
        original_repository = self.plugin.services.repository

        def broken_repository(root):
            repo = original_repository(root)
            repo.enforce_image_limit = Mock(side_effect=OSError("cleanup failed"))
            return repo

        with patch.object(self.plugin, "services", replace(self.plugin.services, repository=broken_repository)):
            with self.assertRaises(OSError):
                await self.plugin.initialize()
        self.assertTrue(self.plugin.vibe_cache._closed)
        self.assertIsNone(self.plugin.client._vibe_cache)
        await self.plugin.initialize()
        self.assertFalse(self.plugin.vibe_cache._closed)

    async def test_jobs_pass_their_own_owner_and_plain_jobs_do_not_pass_cache_arguments(self):
        source = fixtures.event(user="alice")
        owner = self.plugin.owner(source)
        digest = self.plugin.repo.reference(owner, fixtures.PNG)
        await self.plugin.submit(source, ImageRequest(V45, "a tree", vibe=True), "", 1, vibe=digest)
        await self.fixture.finish()
        self.assertEqual(self.plugin.client.generate.await_args.kwargs["cache_owner"], owner)
        self.plugin.client.generate.reset_mock()
        await self.fixture.generate(batch=fixtures.event(user="bob"))
        await self.fixture.finish()
        self.assertNotIn("cache_owner", self.plugin.client.generate.await_args.kwargs)

    async def test_model_parameters_cannot_choose_the_cache_owner(self):
        event = fixtures.event()
        result = await self.plugin.tools(event)[0].execute(event, action="status", cache_owner="bob")
        self.assertIn("不能由工具参数指定", result)
        self.plugin.client.generate.assert_not_awaited()

    async def test_unload_cancels_and_awaits_inflight_encodings(self):
        started, stopped = asyncio.Event(), asyncio.Event()

        async def encode(*_args, **_kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        self.plugin.client.config = config(connection("first", "https://relay.example/native", protocol="native"))
        self.plugin.client.post_once = AsyncMock(side_effect=encode)
        pending = asyncio.create_task(self.plugin.client.encode_vibe(fixtures.PNG, ImageRequest(V45, "a tree"), cache_owner="alice"))
        await asyncio.wait_for(started.wait(), 5)
        await self.plugin.terminate()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertTrue(stopped.is_set())
