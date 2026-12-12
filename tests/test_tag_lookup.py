"""查词服务与 Kira 入口定向回归；单测不发真实网络请求。"""

import asyncio
import inspect
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import test_studio as fixtures
from core.agent.tool import ToolSet
from core.provider import LLMRequest
from core.tag import TagSet
from kira_plugin_nai_studio.core.services import Services
from kira_plugin_nai_studio.core.settings import normalize, with_defaults
from kira_plugin_nai_studio.core.tag_lookup import (
    MAX_BODY,
    TAG_URL,
    TagLookup,
    _RequestRate,
    _retry_delay,
)
from kira_plugin_nai_studio.core.tool_discovery import infer_scope
from kira_plugin_nai_studio.main import NaiStudio


def row(name, count=123, *, category=0, deprecated=False):
    return {"name": name, "post_count": count, "category": category, "is_deprecated": deprecated}


class Reply:
    def __init__(self, payload=None, *, status=200, media="application/json", size=0, headers=None):
        self.status, self.content_type = status, media
        self.headers = headers or {}
        self.body = b"x" * size if size else json.dumps(payload).encode()
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def iter_chunked(self, size):
        for index in range(0, len(self.body), size):
            yield self.body[index:index + size]


class TagLookupTests(unittest.IsolatedAsyncioTestCase):
    def lookup_service(self, *, enabled=lambda: True, interval=0, **options):
        service = TagLookup(enabled=enabled, interval=interval, **options)
        self.addAsyncCleanup(service.close)
        return service

    async def test_transport_uses_only_fixed_unauthenticated_endpoint(self):
        session = SimpleNamespace(get=Mock(side_effect=(Reply([]), Reply([row("orange_cat")]))),
                                  close=AsyncMock())
        with patch("kira_plugin_nai_studio.core.tag_lookup.aiohttp.ClientSession", return_value=session) as create:
            service = self.lookup_service()
            self.assertEqual(create.call_count, 0)
            result = await service.lookup("ORANGE_CA", mode="fuzzy")
            self.assertEqual(result.facts(), {"状态": "找到了", "匹配": "近似", "标签": [
                {"标签": "orange_cat", "类别": "通用", "帖子数": 123, "已废弃": False},
            ]})
            self.assertEqual(create.call_count, 1)
            self.assertFalse(create.call_args.kwargs["trust_env"])
            self.assertFalse(create.call_args.kwargs.get("auth"))
            self.assertIn("User-Agent", create.call_args.kwargs["headers"])
            self.assertEqual([item.args for item in session.get.call_args_list], [(TAG_URL,), (TAG_URL,)])
            first, second = (item.kwargs["trace_request_ctx"] for item in session.get.call_args_list)
            self.assertIsNot(first, second)
            self.assertEqual(first.deadline, second.deadline)
            self.assertEqual(list(create.call_args.kwargs["trace_configs"][0].on_request_headers_sent),
                             [service._before_headers])
            self.assertEqual([{k: v for k, v in item.kwargs.items() if k != "trace_request_ctx"}
                              for item in session.get.call_args_list], [
                {"params": {"search[name]": "orange_ca", "limit": "2"}, "allow_redirects": False},
                {"params": {"search[name_matches]": "*orange_ca*", "search[order]": "count", "limit": "20"},
                 "allow_redirects": False},
            ])
            await service.close()
            session.close.assert_awaited_once()

    async def test_http_send_counts_disconnect_and_limits_real_requests(self):
        seen = []

        async def serve(reader, writer):
            try:
                try:
                    headers = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 2)
                except asyncio.IncompleteReadError:
                    # 客户端可能已建立连接，但并未写入任何 HTTP 请求。
                    return
                target = headers.split(b" ", 2)[1].decode("ascii")
                tag = parse_qs(urlsplit(target).query)["search[name]"][0]
                seen.append(tag)
                if tag == "dropped":
                    # 服务已经读到完整请求，回包前断开。
                    return
                body = json.dumps([row(tag)]).encode()
                status = b"429 Too Many Requests\r\nRetry-After: 7" if tag == "throttled" else b"200 OK"
                writer.write(
                    b"HTTP/1.1 " + status + b"\r\nContent-Type: application/json\r\nConnection: close\r\n"
                    b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body,
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        now = [20.0]
        service = self.lookup_service(clock=lambda: now[0], interval=1, timeout=0.9)
        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            endpoint = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/tags.json"
            with patch("kira_plugin_nai_studio.core.tag_lookup.TAG_URL", endpoint):
                self.assertEqual((await service.lookup("dropped")).state, "failed")
                self.assertEqual(seen, ["dropped"])
                values = await asyncio.gather(*(service.lookup(f"cat_{index}") for index in range(9)))
                self.assertEqual([value.state for value in values], ["found"] * 9)
                self.assertEqual(len(seen), 10)
                self.assertEqual((await service.lookup("cat_9")).state, "failed")
                self.assertEqual(len(seen), 10)
                now[0] += 1
                self.assertEqual((await service.lookup("cat_9")).state, "found")
                self.assertEqual((await service.lookup("cat_10")).state, "failed")
                self.assertEqual((await service.lookup("cat_0")).state, "found")
                self.assertEqual(len(seen), 11)
                now[0] = 22.0
                limited = await service.lookup("throttled", mode="fuzzy")
                self.assertIn("限制了查询频率", limited.reason)
                now[0] = 28.9
                self.assertEqual((await service.lookup("cat_10")).reason, limited.reason)
                self.assertEqual(seen.count("throttled"), 1)
                self.assertEqual(len(seen), 12)
                now[0] = 29.0
                self.assertEqual((await service.lookup("cat_10")).state, "found")
                self.assertEqual(len(seen), 13)

    async def test_invalid_queries_are_rejected_before_any_network(self):
        fetch = AsyncMock()
        service = self.lookup_service(fetch=fetch)
        for value in ("橘猫坐窗台", "orange cat", "cat,dog", "cat\ndog", "cat?", "*cat*", "https://x",
                      "cat&secret=test", "user%40x", "c" * 81, "__", "", None, ["cat"]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                await service.lookup(value)
        with self.assertRaises(ValueError):
            await service.lookup("cat", mode="related")
        fetch.assert_not_awaited()

    async def test_exact_match_wins_and_deprecated_is_not_replaced(self):
        fetch = AsyncMock(side_effect=([row("old_tag", 9, category=4, deprecated=True)], [row("sky")]))
        service = self.lookup_service(fetch=fetch)
        result = await service.lookup("old_tag", mode="fuzzy")
        self.assertEqual(result.facts()["状态"], "标签已废弃")
        self.assertEqual(result.facts()["匹配"], "精确")
        self.assertEqual(result.facts()["标签"][0], {"标签": "old_tag", "类别": "角色", "帖子数": 9, "已废弃": True})
        self.assertEqual((await service.lookup("sky", mode="fuzzy")).state, "found")
        self.assertEqual([args.args[0]["search[name]"] for args in fetch.await_args_list], ["old_tag", "sky"])

    async def test_fuzzy_limits_results_and_favors_active_prefixes(self):
        names = [row("cat_old", 800, deprecated=True), row("wildcat", 900), row("cat_6", 6),
                 row("cat_7", 7), row("cat_1", 1), row("cat_9", 9), row("cat_4", 4),
                 row("cat_2", 2), row("cat_9", 200)]
        fetch = AsyncMock(side_effect=([], names))
        service = self.lookup_service(fetch=fetch)
        result = await service.lookup("cat", mode="fuzzy")
        self.assertEqual([r.name for r in result.rows], ["cat_9", "cat_7", "cat_6", "cat_4", "cat_2"])
        self.assertFalse(any(r.deprecated for r in result.rows))
        self.assertEqual(len(result.facts()["标签"]), 5)

    async def test_http_failures_are_never_cached_as_empty_or_followed_by_fuzzy(self):
        replies = (Reply(status=503), Reply(status=302), Reply(media="text/html"),
                   Reply(size=MAX_BODY + 1), Reply({"tags": []}), Reply([row("unrelated")]),
                   Reply([{"name": "cat"}]), Reply([]))
        session = SimpleNamespace(get=Mock(side_effect=replies), close=AsyncMock())
        with patch("kira_plugin_nai_studio.core.tag_lookup.aiohttp.ClientSession", return_value=session):
            service = self.lookup_service()
            for index in range(len(replies) - 1):
                with self.subTest(index=index):
                    result = await service.lookup("cat", mode="fuzzy")
                    self.assertEqual(result.facts()["状态"], "没查成")
                    self.assertEqual(session.get.call_count, index + 1)
            self.assertEqual((await service.lookup("cat")).facts(), {"状态": "没找到"})
            self.assertEqual(session.get.call_count, len(replies))

    async def test_found_stays_cached_for_one_day_and_empty_for_fifteen_minutes(self):
        now = [0.0]
        fetch = AsyncMock(side_effect=([row("cat")], [], [row("missing")], [row("cat", 55)]))
        service = self.lookup_service(fetch=fetch, clock=lambda: now[0])
        await service.lookup("cat")
        self.assertEqual((await service.lookup("missing")).state, "empty")
        now[0] = 899
        self.assertEqual((await service.lookup("CAT")).rows[0].count, 123)
        self.assertEqual((await service.lookup("missing")).state, "empty")
        self.assertEqual(fetch.await_count, 2)
        now[0] = 900
        self.assertEqual((await service.lookup("missing")).state, "found")
        now[0] = 86399
        self.assertEqual((await service.lookup("cat")).rows[0].count, 123)
        self.assertEqual(fetch.await_count, 3)
        now[0] = 86400
        self.assertEqual((await service.lookup("cat")).rows[0].count, 55)
        self.assertEqual(fetch.await_count, 4)

    async def test_fuzzy_positive_cache_does_not_revalidate_exact_every_fifteen_minutes(self):
        now = [0.0]
        fetch = AsyncMock(side_effect=([], [row("orange_cat")], [row("orange_ca")]))
        service = self.lookup_service(fetch=fetch, clock=lambda: now[0])
        self.assertEqual((await service.lookup("orange_ca", mode="fuzzy")).rows[0].name, "orange_cat")
        now[0] = 86399
        self.assertEqual((await service.lookup("orange_ca", mode="fuzzy")).rows[0].name, "orange_cat")
        self.assertEqual(fetch.await_count, 2)
        now[0] = 86400
        self.assertEqual((await service.lookup("orange_ca", mode="fuzzy")).rows[0].name, "orange_ca")
        self.assertEqual(fetch.await_count, 3)

    async def test_same_word_coalesces_across_modes_and_one_waiter_can_cancel(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def receive(_):
            entered.set()
            await release.wait()
            return [row("cat")]

        fetch = AsyncMock(side_effect=receive)
        service = self.lookup_service(fetch=fetch)
        first = asyncio.create_task(service.lookup("CAT", mode="fuzzy"))
        await entered.wait()
        second = asyncio.create_task(service.lookup("cat"))
        await asyncio.sleep(0)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        release.set()
        self.assertEqual((await second).state, "found")
        fetch.assert_awaited_once()

    def test_rolling_window_and_sustained_credit_are_independent(self):
        rolling = _RequestRate(interval=0)
        for tick in range(10):
            now = tick / 10
            self.assertEqual(rolling.ready_at(now), now)
            rolling.start(now)
        self.assertEqual(rolling.ready_at(0.999), 1.0)
        rolling.start(1.0)
        self.assertAlmostEqual(rolling.ready_at(1.01), 1.1)

        rate = _RequestRate()
        for _ in range(10):
            self.assertEqual(rate.ready_at(100.0), 100.0)
            rate.start(100.0)
        for tick in range(101, 113):
            self.assertEqual(rate.ready_at(tick - 0.01), tick)
            self.assertEqual(rate.ready_at(tick), tick)
            rate.start(tick)
        for _ in range(10):
            self.assertEqual(rate.ready_at(300.0), 300.0)
            rate.start(300.0)
        self.assertEqual(rate.ready_at(300.1), 301.0)

    async def test_one_shared_gate_allows_ten_concurrent_starts_then_refills(self):
        now = [20.0]
        fetch = AsyncMock(side_effect=lambda params: [row(params["search[name]"])])
        service = self.lookup_service(fetch=fetch, clock=lambda: now[0], interval=1, timeout=0.15)
        result = await asyncio.gather(*(service.lookup(f"cat_{i}") for i in range(10)))
        self.assertEqual([item.state for item in result], ["found"] * 10)
        self.assertEqual((await service.lookup("cat_10")).state, "failed")
        self.assertEqual((await service.lookup("cat_0")).state, "found")
        self.assertEqual(fetch.await_count, 10)
        now[0] = 21.0
        self.assertEqual((await service.lookup("cat_10")).state, "found")
        self.assertEqual((await service.lookup("cat_11")).state, "failed")
        self.assertEqual(fetch.await_count, 11)

    async def test_retry_after_blocks_other_uncached_queries_without_retrying(self):
        now = [20.0]
        session = SimpleNamespace(get=Mock(side_effect=(
            Reply([row("cat")]), Reply(status=429, headers={"Retry-After": "7"}), Reply([row("dog")]),
        )), close=AsyncMock())
        with patch("kira_plugin_nai_studio.core.tag_lookup.aiohttp.ClientSession", return_value=session):
            service = self.lookup_service(clock=lambda: now[0])
            self.assertEqual((await service.lookup("cat")).state, "found")
            first = await service.lookup("dog", mode="fuzzy")
            self.assertIn("限制了查询频率", first.reason)
            now[0] = 26.9
            self.assertEqual((await service.lookup("sky")).reason, first.reason)
            self.assertEqual((await service.lookup("cat")).state, "found")
            self.assertEqual(session.get.call_count, 2)
            now[0] = 27.0
            self.assertEqual((await service.lookup("dog")).state, "found")
            self.assertEqual(session.get.call_count, 3)

    def test_retry_after_http_date_and_default(self):
        with patch("kira_plugin_nai_studio.core.tag_lookup.time.time", return_value=0):
            self.assertEqual(_retry_delay("Thu, 01 Jan 1970 00:00:30 GMT"), 30.0)
        for invalid in (None, "0", "not-a-date", "9" * 500):
            self.assertEqual(_retry_delay(invalid), 1.0)

    async def test_global_throttle_spaces_distinct_network_requests(self):
        starts = []
        loop = asyncio.get_running_loop()

        async def receive(params):
            starts.append(loop.time())
            return [row(params["search[name]"])]

        service = self.lookup_service(fetch=receive, interval=0.04, burst=1, timeout=0.9)
        results = await asyncio.gather(*(service.lookup(word) for word in ("cat", "dog", "sky")))
        self.assertEqual([r.state for r in results], ["found", "found", "found"])
        self.assertGreaterEqual(starts[1] - starts[0], 0.038)
        self.assertGreaterEqual(starts[2] - starts[1], 0.038)

    async def test_total_deadline_includes_the_wait_before_fuzzy_network(self):
        fetch = AsyncMock(return_value=[])
        service = self.lookup_service(fetch=fetch, interval=0.18, burst=1, timeout=0.05)
        started = asyncio.get_running_loop().time()
        result = await service.lookup("cat", mode="fuzzy")
        self.assertEqual(result.state, "failed")
        self.assertIn("时间到", result.reason)
        self.assertLess(asyncio.get_running_loop().time() - started, 0.5)
        fetch.assert_awaited_once()
        self.assertEqual((await service.lookup("cat")).state, "empty")

    async def test_disable_blocks_queued_work_cache_hits_and_new_calls(self):
        enabled = [True]
        fetch = AsyncMock(return_value=[row("cat")])
        service = self.lookup_service(fetch=fetch, enabled=lambda: enabled[0], interval=0.07, burst=1, timeout=0.9)
        self.assertEqual((await service.lookup("cat")).state, "found")
        waiting = asyncio.Event()
        request = service._request

        async def queued(*args):
            waiting.set()
            return await request(*args)

        with patch.object(service, "_request", side_effect=queued):
            pending = asyncio.create_task(service.lookup("dog"))
            await waiting.wait()
            enabled[0] = False
        self.assertEqual((await pending).state, "disabled")
        self.assertEqual((await service.lookup("cat")).state, "disabled")
        self.assertEqual((await service.lookup("dog")).state, "disabled")
        fetch.assert_awaited_once()

    async def test_three_distinct_words_and_cached_repeat(self):
        async def receive(params):
            return [row(params["search[name]"])]

        fetch = AsyncMock(side_effect=receive)
        service = self.lookup_service(fetch=fetch)
        for word in ("cat", "dog", "sky", "cat"):
            self.assertEqual((await service.lookup(word)).state, "found")
        self.assertEqual(fetch.await_count, 3)

    async def test_close_cancels_active_lookup(self):
        entered, cleaned = asyncio.Event(), asyncio.Event()

        async def receive(_):
            try:
                entered.set()
                await asyncio.Future()
            finally:
                cleaned.set()

        service = self.lookup_service(fetch=receive)
        lookup = asyncio.create_task(service.lookup("cat"))
        await entered.wait()
        await service.close()
        with self.assertRaises(asyncio.CancelledError):
            await lookup
        self.assertTrue(cleaned.is_set())
        self.assertEqual((await service.lookup("cat")).state, "disabled")


class TagToolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ctx = fixtures.context(tmp.name)
        self.ctx.tool_mgr = SimpleNamespace(register_tool=Mock(), unregister_tool=Mock())
        self.fetch = AsyncMock(return_value=[row("orange_cat")])
        services = Services(tag_lookup=lambda **kwargs: TagLookup(fetch=self.fetch, interval=0, **kwargs))
        self.plugin = NaiStudio(self.ctx, fixtures.defaults(), services=services)
        await self.plugin.initialize()
        self.addAsyncCleanup(self.plugin.terminate)
        await self.plugin.worker.close()
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("查标签不得调用图片接口"))

    def test_config_boolean_defaults_on_and_preserves_false(self):
        self.assertIs(with_defaults({})["access"]["tag_lookup"], True)
        cfg = fixtures.defaults()
        cfg["access"]["tag_lookup"] = False
        self.assertIs(normalize(cfg)["access"]["tag_lookup"], False)
        cfg["access"]["tag_lookup"] = "false"
        with self.assertRaises(ValueError):
            normalize(cfg)

    def test_explicit_lookup_routing_does_not_steal_ordinary_drawing_or_gallery(self):
        for text in ("用 NAI 查一下标签 orange_cat", "用 NAI 模糊查标签 orange_cat",
                     "用 NAI 核对 orange_cat 是不是有效标签", "NovelAI check Danbooru tags",
                     "用 nai 查这三个标签：orange_cat、rain、o_o",
                     "用 nai 查一下 Danbooru 上「橘猫」的准确标签写法，标签名就是 orange cat",
                     "用 nai 查一下 Danbooru 上有没有 silver hair",
                     "用 nai 查 silver hair、ahoge 在 Danbooru 上有没有",
                     "用 nai 查一下 silver hair 是不是标签"):
            with self.subTest(text=text):
                self.assertEqual(infer_scope(text, active=True).operation, "tags")
        for text, action in (("用 NAI 画一只猫，提示词带上标签 orange_cat", "generate"),
                             ("用 NAI 画一只猫，不用查标签", "generate"),
                             ("用 NAI 画一只猫，不用查 Danbooru 上有没有这个词", "generate"),
                             ("用 NAI 画一只猫，提示词带上 Danbooru 标签 orange_cat", "generate"),
                             ("用 NAI 找一张带橘猫标签的旧图", "find"),
                             ("Use NAI to draw a cat; do not check tags", "generate")):
            with self.subTest(text=text):
                self.assertEqual(infer_scope(text, active=True).operation, action)

    async def test_named_lookup_uses_fixed_schema_and_never_enqueues_drawing(self):
        event = fixtures.event(user="alice", text="用 NAI 查一下标签 orange_cat")
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(event, request, TagSet())
        tool = request.tool_set.get("nai")
        fields = tool.get_schema()["parameters"]["properties"]
        self.assertEqual(fields["action"]["enum"], ["prepare", *sorted(tool.parts)])
        self.assertEqual(set(fields), {"action", "operation", "features", "effect_name", "params"})
        result = json.loads(await tool.execute(event, action="tags", tag="orange_cat"))
        self.assertEqual(result["状态"], "找到了")
        self.assertEqual(result["标签"][0]["标签"], "orange_cat")
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.fetch.assert_awaited_once_with({"search[name]": "orange_cat", "limit": "2"})
        self.plugin.client.generate.assert_not_awaited()

    async def test_three_direct_lookups_share_one_event_without_a_turn_limit(self):
        self.fetch.side_effect = lambda params: [row(params["search[name]"])]
        event = fixtures.event(user="alice", text="用 nai 查这三个标签：orange_cat、rain、o_o")
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(event, request, TagSet())
        tool = request.tool_set.get("nai")
        self.assertEqual(
            tool.get_schema()["parameters"]["properties"]["action"]["enum"],
            ["prepare", *sorted(tool.parts)],
        )
        for tag in ("orange_cat", "rain", "o_o"):
            result = json.loads(await tool.execute(event, action="tags", tag=tag))
            self.assertEqual(result["标签"][0]["标签"], tag)
        self.assertEqual(self.fetch.await_count, 3)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_prepare_does_not_query_and_stale_tools_recheck_the_switch(self):
        event = fixtures.event(user="alice", text="帮我看看这个标签")
        tool = self.plugin.tools(event)[0]
        fields = tool.get_schema()["parameters"]["properties"]
        self.assertNotIn("tag", fields)
        self.assertIn("tags", fields["operation"]["enum"])
        reply = json.loads(await tool.execute(event, action="prepare", operation="tags"))
        self.assertEqual([item["字段"] for item in reply["字段"]], ["tag", "match"])
        self.assertTrue(reply["字段"][0]["必填"])
        self.assertEqual(reply["字段"][1]["可选值"], ["exact", "fuzzy"])
        schema_before = json.dumps(tool.get_schema(), sort_keys=True)
        self.fetch.assert_not_awaited()
        self.plugin.plugin_cfg["access"]["tag_lookup"] = False
        self.assertIn(
            "unknown_action",
            json.dumps(await tool.execute(event, action="tags", tag="orange_cat"), ensure_ascii=False),
        )
        self.assertEqual(json.dumps(tool.get_schema(), sort_keys=True), schema_before)
        self.assertNotIn(
            "tags", self.plugin.tools(event)[0].get_schema()["parameters"]["properties"]["operation"]["enum"]
        )
        self.assertIn("未提供", await tool.execute(event, action="prepare", operation="tags"))
        self.assertEqual(json.loads(await self.plugin.nai_tags(event, "orange_cat"))["状态"], "查标签已关闭")
        self.fetch.assert_not_awaited()

    async def test_allowlist_denies_action_and_direct_handler(self):
        self.plugin.plugin_cfg["access"]["mode"] = "allowlist"
        event = fixtures.event(user="bob", text="用 NAI 查标签 orange_cat")
        tool = self.plugin.tools(event)[0]
        self.assertNotIn("tags", tool.get_schema()["parameters"]["properties"]["operation"]["enum"])
        with self.assertRaisesRegex(ValueError, "白名单"):
            await self.plugin.nai_tags(event, "orange_cat")
        self.fetch.assert_not_awaited()

    async def test_ordinary_preview_never_calls_tag_network_and_preserves_tool_fields(self):
        event = fixtures.event(user="alice", text="先预览，用 NAI 画一只猫，不用查标签")
        tool = self.plugin.tools(event)[0]
        fields = tool.get_schema()["parameters"]["properties"]
        self.assertEqual(fields["action"]["enum"], ["prepare", *sorted(tool.parts)])
        self.assertIn("params", fields)
        self.assertNotIn("tag", fields)
        result = json.loads(await tool.execute(event, action="generate", prompt="cat"))
        self.assertEqual(result["状态"], "预览")
        self.fetch.assert_not_awaited()
        self.plugin.client.generate.assert_not_awaited()

    async def test_registered_global_tool_builds_and_routes_to_the_live_entry(self):
        self.ctx.tool_mgr.register_tool.assert_called_once()
        registered = self.ctx.tool_mgr.register_tool.call_args.kwargs
        self.assertEqual(registered["name"], "nai")
        self.assertTrue(inspect.iscoroutinefunction(registered["func"]))
        event = fixtures.event(user="alice", text="用 NAI 查标签 orange_cat")
        result = await registered["func"](event, action="tags", tag="orange_cat")
        self.assertEqual(result["状态"], "找到了")
        self.fetch.assert_awaited_once()
