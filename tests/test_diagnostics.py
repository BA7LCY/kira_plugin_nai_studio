"""余额查询与延迟测速：查不到就静默换下一家，文案要让人看得懂。"""

import asyncio
import json
import unittest
from unittest.mock import patch

import aiohttp
from kira_plugin_nai_studio.core import client as transport
from kira_plugin_nai_studio.core import diagnostics, providers
from kira_plugin_nai_studio.core.client import ImageClient

BALANCE = {"tier": 1, "fixed": 30, "purchased": 5}


def connection(identifier, url=None, keys=None, protocol="native", proxy=""):
    """一条能通过 providers 校验的连接；官方连接的地址留空。"""
    return {
        "id": identifier,
        "name": identifier,
        "protocol": protocol,
        "base_url": f"https://{identifier}.example/native" if url is None else url,
        "keys": list(keys or [f"key-{identifier}"]),
        "proxy": proxy,
    }


def config(*entries):
    return {
        "connections": json.dumps(list(entries), ensure_ascii=False),
        "chain": "[]",
        "breaker_cooldown": 0,
    }


def default_entries():
    """两家第三方加一家官方，恰好覆盖三种地址来源。"""
    return [
        connection("first"),
        connection("second"),
        connection("official", url="", protocol="novelai"),
    ]


class Answer:
    """一条准备好的应答：状态、正文、要抛的异常和它「花掉」的秒数。"""

    def __init__(self, status=200, body=b"{}", error=None, delay=0.0):
        self.status, self.body, self.error, self.delay = status, body, error, delay


class Body:
    """read_response 只用到 iter_chunked。"""

    def __init__(self, body):
        self.body = body

    async def iter_chunked(self, size):
        yield self.body


class Response:
    def __init__(self, answer):
        self.status = answer.status
        self.body = answer.body
        self.headers = {}
        self.content = Body(answer.body)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


class Clock:
    """只提供 monotonic 的假时钟，由桩应答推进，让毫秒数固定下来。"""

    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Wire:
    """假的 aiohttp transport：按顺序吐出应答，并记录每次请求。"""

    def __init__(self, answers, clock=None):
        self.answers = list(answers)
        self.calls = []
        self.sessions = []
        self.clock = clock

    def session(self, **options):
        self.sessions.append(options)
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    def _answer(self):
        answer = self.answers.pop(0)
        if self.clock is not None:
            self.clock.advance(answer.delay)
        if answer.error is not None:
            raise answer.error
        return Response(answer)

    def get(self, endpoint, **options):
        self.calls.append((endpoint, options))
        return self._answer()

    def post(self, endpoint, **options):
        self.calls.append((endpoint, options))
        return self._answer()


class SubscriptionTests(unittest.IsolatedAsyncioTestCase):
    """余额查询只读诊断：查不到换下一家，不写账本也不熔断。"""

    async def ask(self, answers, entries=None):
        client = ImageClient(config(*(default_entries() if entries is None else entries)))
        wire = Wire(answers)
        with patch.object(transport.aiohttp, "ClientSession", wire.session):
            return client, wire, await client.subscription()

    async def test_a_200_with_counts_is_the_answer(self):
        client, wire, result = await self.ask([Answer(body=json.dumps(BALANCE).encode())])
        self.assertEqual(result, {"provider": "first", "fixed": 30, "purchased": 5})
        self.assertEqual(len(wire.calls), 1)
        endpoint, options = wire.calls[0]
        self.assertEqual(endpoint, "https://first.example/native/user/subscription")
        self.assertEqual(options["headers"]["Authorization"], "Bearer key-first")
        self.assertEqual(client.health.snapshot(), {})

    async def test_a_404_moves_to_the_next_connection(self):
        answers = [Answer(status=404), Answer(body=json.dumps(BALANCE).encode())]
        _client, wire, result = await self.ask(answers)
        self.assertEqual(result["provider"], "second")
        self.assertEqual(
            [call[0] for call in wire.calls],
            [
                "https://first.example/native/user/subscription",
                "https://second.example/native/user/subscription",
            ],
        )

    async def test_a_403_moves_to_the_next_connection_without_benching_the_key(self):
        answers = [Answer(status=403), Answer(body=json.dumps(BALANCE).encode())]
        client, _wire, result = await self.ask(answers)
        self.assertEqual(result["provider"], "second")
        self.assertEqual(client.health.snapshot(), {})
        fingerprint = providers.key_fingerprint("key-first")
        self.assertEqual(client.health.key_cooling("first", fingerprint), 0)

    async def test_a_bad_json_body_moves_to_the_next_connection(self):
        answers = [Answer(body=b"<html>oops</html>"), Answer(body=json.dumps(BALANCE).encode())]
        _client, _wire, result = await self.ask(answers)
        self.assertEqual(result["provider"], "second")

    async def test_a_timeout_moves_to_the_next_connection(self):
        answers = [Answer(error=asyncio.TimeoutError()), Answer(body=json.dumps(BALANCE).encode())]
        _client, _wire, result = await self.ask(answers)
        self.assertEqual(result["provider"], "second")

    async def test_a_network_error_moves_to_the_next_connection(self):
        answers = [
            Answer(error=aiohttp.ClientError("boom")),
            Answer(body=json.dumps(BALANCE).encode()),
        ]
        _client, _wire, result = await self.ask(answers)
        self.assertEqual(result["provider"], "second")

    async def test_a_json_without_the_counts_is_not_an_answer(self):
        answers = [Answer(body=b'{"tier": 3}'), Answer(body=json.dumps(BALANCE).encode())]
        _client, _wire, result = await self.ask(answers)
        self.assertEqual(result["provider"], "second")

    async def test_a_json_array_is_not_an_answer(self):
        answers = [Answer(body=b"[1, 2]"), Answer(body=json.dumps(BALANCE).encode())]
        _client, _wire, result = await self.ask(answers)
        self.assertEqual(result["provider"], "second")

    async def test_no_connection_supports_it_returns_none(self):
        answers = [Answer(status=404), Answer(status=403), Answer(body=b"{}")]
        client, wire, result = await self.ask(answers)
        self.assertIsNone(result)
        self.assertEqual(len(wire.calls), 3)
        self.assertEqual(client.health.snapshot(), {})

    async def test_the_official_connection_asks_the_default_address(self):
        entries = [connection("official", url="", protocol="novelai")]
        _client, wire, result = await self.ask([Answer(body=json.dumps(BALANCE).encode())], entries)
        self.assertEqual(result["provider"], "official")
        self.assertEqual(wire.calls[0][0], "https://image.novelai.net/user/subscription")

    async def test_the_connection_proxy_is_used(self):
        entries = [connection("first", proxy="http://127.0.0.1:7890")]
        _client, wire, _result = await self.ask(
            [Answer(body=json.dumps(BALANCE).encode())], entries
        )
        self.assertEqual(wire.calls[0][1]["proxy"], "http://127.0.0.1:7890")

    async def test_a_body_over_the_limit_is_skipped(self):
        answers = [Answer(body=b"{" + b" " * (64 * 1024) + b"}")]
        _client, wire, result = await self.ask(answers, [connection("first")])
        self.assertIsNone(result)
        self.assertEqual(len(wire.calls), 1)

    async def test_the_answer_reads_as_one_sentence(self):
        _client, _wire, result = await self.ask([Answer(body=json.dumps(BALANCE).encode())])
        self.assertEqual(diagnostics.balance_line(result), "剩余 35 张（订阅 30 + 购买 5）")


class LatencyTests(unittest.IsolatedAsyncioTestCase):
    """延迟测速复用 probe 的目标和地址，只把通断换成毫秒。"""

    async def measure(self, answers, entries=None, timeout=None):
        client = ImageClient(config(*(default_entries() if entries is None else entries)))
        clock = Clock()
        wire = Wire(answers, clock)
        with (
            patch.object(transport.aiohttp, "ClientSession", wire.session),
            patch.object(transport, "time", clock),
        ):
            rows = await client.probe_detail(timeout)
        return client, wire, rows

    async def test_rows_come_back_fastest_first_with_rounded_milliseconds(self):
        answers = [Answer(delay=0.3006), Answer(delay=0.1204), Answer(delay=0.2)]
        client, wire, rows = await self.measure(answers)
        self.assertEqual(rows, [("second", 120), ("official", 200), ("first", 301)])
        self.assertEqual(len(wire.calls), 3)
        self.assertEqual(client.health.snapshot(), {})

    async def test_the_measured_address_matches_probe(self):
        _client, wire, rows = await self.measure([Answer(delay=0.05)], [connection("first")])
        self.assertEqual(wire.calls[0][0], "https://first.example/native/ai/generate-image")
        self.assertEqual(wire.calls[0][1]["headers"]["Authorization"], "Bearer key-first")
        self.assertEqual(rows, [("first", 50)])

    async def test_the_openai_connection_is_measured_on_the_openai_path(self):
        entries = [connection("first", url="https://first.example/v1", protocol="openai")]
        _client, wire, rows = await self.measure([Answer(delay=0.05)], entries)
        self.assertEqual(wire.calls[0][0], "https://first.example/v1/images/generations")
        self.assertEqual(rows, [("first", 50)])

    async def test_failed_targets_are_skipped(self):
        answers = [Answer(error=asyncio.TimeoutError()), Answer(status=404), Answer(delay=0.09)]
        _client, wire, rows = await self.measure(answers)
        self.assertEqual(rows, [("official", 90)])
        self.assertEqual(len(wire.calls), 3)

    async def test_an_unusable_endpoint_is_not_a_sample(self):
        answers = [
            Answer(status=401),
            Answer(delay=0.1),
            Answer(error=aiohttp.ClientError("boom")),
        ]
        _client, _wire, rows = await self.measure(answers)
        self.assertEqual(rows, [("second", 100)])

    async def test_every_target_failing_is_an_empty_list(self):
        answers = [Answer(error=aiohttp.ClientError("boom"))] * 3
        client, wire, rows = await self.measure(answers)
        self.assertEqual(rows, [])
        self.assertEqual(len(wire.calls), 3)
        self.assertEqual(client.health.snapshot(), {})

    async def test_each_measurement_gets_ten_seconds_by_default(self):
        _client, wire, _rows = await self.measure([Answer(delay=0.01)], [connection("first")])
        self.assertEqual(wire.sessions[0]["timeout"].total, 10)

    async def test_the_caller_can_give_a_shorter_budget(self):
        _client, wire, _rows = await self.measure(
            [Answer(delay=0.01)], [connection("first")], timeout=3.5
        )
        self.assertEqual(wire.sessions[0]["timeout"].total, 3.5)

    async def test_a_broken_timeout_falls_back_to_ten_seconds(self):
        _client, wire, _rows = await self.measure(
            [Answer(delay=0.01)], [connection("first")], timeout="很久"
        )
        self.assertEqual(wire.sessions[0]["timeout"].total, 10)


class BalanceLineTests(unittest.TestCase):
    def test_no_answer_says_where_to_look(self):
        self.assertEqual(
            diagnostics.balance_line(None),
            "接口没有提供余额查询，查不到就去官方网页看",
        )

    def test_counts_add_up_in_one_sentence(self):
        result = {"provider": "first", "fixed": 30, "purchased": 5}
        self.assertEqual(diagnostics.balance_line(result), "剩余 35 张（订阅 30 + 购买 5）")

    def test_a_zero_balance_still_reads_as_a_number(self):
        self.assertEqual(
            diagnostics.balance_line({"fixed": 0, "purchased": 0}),
            "剩余 0 张（订阅 0 + 购买 0）",
        )

    def test_a_broken_result_reads_as_no_answer(self):
        results = (
            {"fixed": 10},
            {},
            {"fixed": "很多", "purchased": 1},
            ["x"],
            {"fixed": -1, "purchased": 2},
        )
        for result in results:
            with self.subTest(result=result):
                self.assertEqual(diagnostics.balance_line(result), diagnostics.NO_BALANCE)


class LatencyLineTests(unittest.TestCase):
    def test_nothing_measured_says_so(self):
        self.assertEqual(diagnostics.latency_line([]), "暂时没测到接口延迟")

    def test_the_fastest_three_are_listed(self):
        rows = [("first", 120), ("second", 340), ("third", 500), ("fourth", 700)]
        self.assertEqual(
            diagnostics.latency_line(rows),
            "接口延迟：first 120ms、second 340ms、third 500ms",
        )

    def test_the_limit_can_be_lowered_and_never_drops_below_one(self):
        rows = [("first", 120), ("second", 340)]
        self.assertEqual(diagnostics.latency_line(rows, 1), "接口延迟：first 120ms")
        self.assertEqual(diagnostics.latency_line(rows, 0), "接口延迟：first 120ms")

    def test_broken_rows_are_skipped(self):
        rows = [None, ("first", 120), ("bad",), ("second", "340")]
        self.assertEqual(
            diagnostics.latency_line(rows, 10),
            "接口延迟：first 120ms、second 340ms",
        )

    def test_every_row_broken_reads_as_nothing_measured(self):
        self.assertEqual(diagnostics.latency_line([None, ("bad",)]), diagnostics.NO_LATENCY)


if __name__ == "__main__":
    unittest.main()
