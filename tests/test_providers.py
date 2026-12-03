"""Connection-list validation, chain order and health."""

import json
import time
import unittest
from unittest import mock

from kira_plugin_nai_studio.core import providers
from kira_plugin_nai_studio.core.providers import (
    Health,
    dump_chain,
    dump_connections,
    load_chain,
    load_connections,
)

URL = "https://example.com/v1"


def entry(
    identifier="relay",
    url=URL,
    key="key",
    protocol="openai",
    name=None,
    stream=False,
    cost_limit=True,
    keys=None,
    proxy="",
):
    data = {
        "id": identifier,
        "name": name if name is not None else identifier,
        "protocol": protocol,
        "base_url": url,
        "proxy": proxy,
        "stream": stream,
        "cost_limit": cost_limit,
    }
    # 普通夹具写当前列表；坏列表保持原样，确保校验正面拒绝。
    data["keys"] = [key] if keys is None else (list(keys) if isinstance(keys, list) else keys)
    return data


def config(entries=None, chain=None, **extra):
    data = {
        "connections": json.dumps(entries or [], ensure_ascii=False),
        "chain": json.dumps(chain or [], ensure_ascii=False),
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
    def __init__(self):
        self.data = {}
        self.saved = []
        self.cleared = []

    def provider_stats(self):
        return self.data

    def save_provider_stat(self, identifier, value):
        self.saved.append(identifier)
        self.data[identifier] = value

    def clear_provider_stat(self, identifier):
        self.cleared.append(identifier)
        self.data.pop(identifier, None)

    def clear_provider_stats(self):
        self.cleared.append(None)
        self.data.clear()


class BrokenStore:
    def provider_stats(self):
        raise RuntimeError("read failed")

    def save_provider_stat(self, identifier, value):
        raise RuntimeError("write failed")

    def clear_provider_stat(self, identifier):
        raise RuntimeError("clear failed")

    def clear_provider_stats(self):
        raise RuntimeError("clear all failed")


class CleanTests(unittest.TestCase):
    def test_defaults_and_normalisation(self):
        loaded = load_connections(
            config([{"id": " RELAY ", "base_url": f" {URL} ", "keys": [" key "]}])
        )
        self.assertEqual(
            loaded,
            [
                {
                    "id": "relay",
                    "name": "relay",
                    "protocol": "openai",
                    "base_url": URL,
                    "keys": ["key"],
                    "proxy": "",
                    "stream": False,
                    "cost_limit": True,
                }
            ],
        )

    def test_a_version_path_stays_in_the_address(self):
        loaded = load_connections(
            config([entry("relay", url="https://example.com/v1/")])
        )
        self.assertEqual(loaded[0]["base_url"], "https://example.com/v1")
        self.assertEqual(loaded[0]["protocol"], "openai")

    def test_a_native_family_address_keeps_its_suffix(self):
        for suffix in ("/native", "/ai"):
            with self.subTest(suffix=suffix):
                loaded = load_connections(
                    config([
                        entry(
                            "relay",
                            url="https://relay.example" + suffix,
                            protocol="native",
                        )
                    ])
                )
                self.assertEqual(loaded[0]["protocol"], "native")
                self.assertEqual(loaded[0]["base_url"], "https://relay.example" + suffix)

    def test_the_suffix_alone_names_the_wire(self):
        cases = (
            ("https://relay.example/v1", "openai"),
            ("https://relay.example/native", "native"),
            ("https://relay.example/ai", "native"),
        )
        for url, expected in cases:
            with self.subTest(url=url):
                loaded = load_connections(
                    config([{"id": "relay", "base_url": url, "keys": ["k"]}])
                )
                self.assertEqual(loaded[0]["protocol"], expected)

    def test_a_suffix_that_contradicts_the_type_is_refused(self):
        for protocol, url in (
            ("openai", "https://relay.example/native"),
            ("native", "https://relay.example/v1"),
        ):
            with self.subTest(protocol=protocol, url=url), self.assertRaisesRegex(
                ValueError, "地址和接口类型对不上"
            ):
                load_connections(config([entry("relay", url=url, protocol=protocol)]))

    def test_a_native_entry_needs_an_address(self):
        with self.assertRaisesRegex(ValueError, "缺少接口地址"):
            load_connections(config([entry("relay", url="", protocol="native")]))

    def test_an_official_entry_cannot_point_at_a_relay_host(self):
        with self.assertRaisesRegex(ValueError, "官方接口不用填地址"):
            load_connections(config([entry("relay", url="https://relay.example/native", protocol="novelai")]))

    def test_a_trailing_slash_is_accepted(self):
        loaded = load_connections(
            config([entry("relay", url="https://example.com/v1/")])
        )
        self.assertEqual(loaded[0]["base_url"], "https://example.com/v1")

    def test_entries_must_be_objects(self):
        for raw in ("[1]", '["relay"]', "[null]"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "连接需为对象"):
                load_connections({"connections": raw})

    def test_invalid_id(self):
        for identifier in ("", "-lead", "relay!", "has space", "x" * 33):
            with self.subTest(identifier=identifier), self.assertRaisesRegex(
                ValueError, "连接 id 无效"
            ):
                load_connections(config([entry(identifier)]))

    def test_name_too_long(self):
        with self.assertRaisesRegex(ValueError, "的名称过长"):
            load_connections(config([entry("relay", name="长" * 41)]))

    def test_invalid_protocol(self):
        with self.assertRaisesRegex(ValueError, "的接口类型无效"):
            load_connections(config([entry("relay", protocol="grpc")]))

    def test_invalid_base_url(self):
        for url in ("ftp://example.com", "https://", "https://example.com/?q=1",
                    "https://example.com/#x", "https://user:pw@example.com"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "HTTP\\(S\\) 地址"):
                load_connections(config([entry("relay", url=url)]))

    def test_openai_requires_a_base_url(self):
        with self.assertRaisesRegex(ValueError, "缺少接口地址"):
            load_connections(config([entry("relay", url="")]))

    def test_novelai_entry_may_omit_the_base_url(self):
        loaded = load_connections(
            config([entry("novelai", url="", key="k", protocol="novelai")])
        )
        self.assertEqual(loaded[0]["base_url"], "")
        self.assertEqual(loaded[0]["protocol"], "novelai")

    def test_retired_protocol_is_not_reinterpreted_as_native(self):
        for url in ("", "https://example.com/native"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "接口类型无效"):
                load_connections(config([entry("relay", url=url, protocol="novelai-relay")]))

    def test_api_key_too_long(self):
        with self.assertRaisesRegex(ValueError, "的密钥过长"):
            load_connections(config([entry("relay", key="k" * 401)]))

    def test_stream_must_be_boolean(self):
        for value in ("yes", 1, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "流式开关需为布尔值"):
                load_connections(config([entry("relay", stream=value)]))

    def test_json_and_list_errors(self):
        with self.assertRaisesRegex(ValueError, "连接列表不是有效 JSON"):
            load_connections({"connections": "{not json"})
        with self.assertRaisesRegex(ValueError, "连接列表需为数组"):
            load_connections({"connections": '"relay"'})

    def test_at_most_twelve_connections(self):
        entries = [entry(f"relay{index}") for index in range(providers.MAX_CONNECTIONS + 1)]
        with self.assertRaisesRegex(ValueError, "最多 12 条连接"):
            load_connections(config(entries))

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "连接 id 重复：relay"):
            load_connections(config([entry("relay"), entry("relay")]))


class EmptyConfigTests(unittest.TestCase):
    def test_no_connections_key(self):
        self.assertEqual(load_connections({}), [])

    def test_legacy_keys_are_ignored(self):
        loaded = load_connections(
            {
                "primary_base_url": "https://primary.example/v1",
                "primary_api_key": "primary-key",
                "protocol": "novelai",
                "novelai_api_key": "official-key",
            }
        )
        self.assertEqual(loaded, [])

    def test_empty_string_means_no_connections(self):
        self.assertEqual(load_connections({"connections": ""}), [])


class ChainTests(unittest.TestCase):
    entries = [
        entry("a"), entry("b"), entry("c"),
    ]

    def test_unknown_ids_are_pruned_and_missing_ones_appended(self):
        order = load_chain({"chain": json.dumps(["c", "ghost"])}, self.entries)
        self.assertEqual(order, ["c", "a", "b"])

    def test_blank_chain_keeps_the_list_order(self):
        self.assertEqual(load_chain({}, self.entries), ["a", "b", "c"])
        self.assertEqual(load_chain({"chain": "[]"}, self.entries), ["a", "b", "c"])

    def test_invalid_json_is_reported(self):
        with self.assertRaisesRegex(ValueError, "连接顺序不是有效 JSON"):
            load_chain({"chain": "nope"}, self.entries)

    def test_wrong_shape_falls_back_to_list_order(self):
        self.assertEqual(load_chain({"chain": '{"a": 1}'}, self.entries), ["a", "b", "c"])
        self.assertEqual(load_chain({"chain": '"a"'}, self.entries), ["a", "b", "c"])

    def test_dump_chain_filters_unknown_ids(self):
        self.assertEqual(dump_chain(["c", "ghost"], self.entries), '["c"]')


class RoundTripTests(unittest.TestCase):
    def test_dump_and_load_are_stable(self):
        entries = [
            entry("relay", key="secret", name="中转", stream=True),
            entry("novelai", url="", key="official", protocol="novelai"),
        ]
        dumped = dump_connections(entries)
        self.assertNotIn("api_key", dumped)
        self.assertEqual(
            [item["keys"] for item in json.loads(dumped)],
            [["secret"], ["official"]],
        )
        loaded = load_connections({"connections": dumped})
        # The settings page normalises by loading and dumping again; that second
        # dump must be byte-identical or every save rewrites the document.
        self.assertEqual(dump_connections(loaded), dumped)
        self.assertEqual(load_connections({"connections": dump_connections(loaded)}), loaded)

    def test_dump_normalises_before_writing(self):
        dumped = dump_connections([entry(" RELAY ", name=" 中转 ")])
        loaded = json.loads(dumped)
        self.assertEqual(loaded[0]["id"], "relay")
        self.assertEqual(loaded[0]["name"], "中转")
        self.assertTrue(dumped.startswith("["))
        self.assertNotIn("\\u4e2d", dumped)


class HealthTests(unittest.TestCase):
    def test_failure_counter_and_threshold(self):
        health = Health()
        health.configure(3, 60)
        health.record("relay", False, error="down")
        health.record("relay", False, error="down")
        self.assertEqual(health.entry("relay")["consecutive"], 2)
        self.assertTrue(health.available("relay"))
        self.assertEqual(health.cooling("relay"), 0)

        health.record("relay", False, error="down")
        self.assertEqual(health.entry("relay")["attempts"], 3)
        self.assertEqual(health.entry("relay")["consecutive"], 3)
        self.assertEqual(health.entry("relay")["last_error"], "down")
        self.assertFalse(health.available("relay"))
        self.assertAlmostEqual(health.cooling("relay"), 60, delta=2)

    def test_success_resets_the_counter_and_the_breaker(self):
        health = Health()
        health.configure(2, 60)
        health.record("relay", False)
        health.record("relay", True)
        self.assertEqual(health.entry("relay")["consecutive"], 0)
        self.assertEqual(health.entry("relay")["successes"], 1)
        health.record("relay", False)
        self.assertTrue(health.available("relay"))

    def test_zero_cooldown_never_blocks(self):
        health = Health(threshold=1, cooldown=0)
        health.record("relay", False)
        self.assertEqual(health.entry("relay")["cooling_until"], 0)
        self.assertTrue(health.available("relay"))

    def test_configure_clamps_both_values(self):
        health = Health()
        health.configure(0, -10)
        self.assertEqual((health.threshold, health.cooldown), (1, 0))
        health.configure("5", "30")
        self.assertEqual((health.threshold, health.cooldown), (5, 30))

    def test_latency_keeps_the_latest_samples(self):
        health = Health(samples=3)
        for value in (1, 2, 3, 4, 5):
            health.record("relay", True, elapsed=value)
        self.assertEqual(health.entry("relay")["latency"], [3.0, 4.0, 5.0])

    def test_reset_one_or_all(self):
        health = Health()
        health.record("relay", False)
        health.record("backup", False)
        health.reset("relay")
        self.assertEqual(health.entry("relay")["attempts"], 0)
        self.assertEqual(health.entry("backup")["attempts"], 1)
        health.reset()
        self.assertEqual(health.snapshot(), {})

    def test_state_is_loaded_from_the_store_once(self):
        store = Store()
        store.data["relay"] = state(attempts=2, cooling_until=time.time() + 60)
        health = Health(store=store)
        self.assertFalse(health.available("relay"))
        self.assertEqual(health.snapshot()["relay"]["attempts"], 2)
        self.assertEqual(store.saved, [])

    def test_records_are_persisted_and_reset_clears_them(self):
        store = Store()
        health = Health(store=store)
        health.record("relay", False, error="boom")
        self.assertEqual(store.saved, ["relay"])
        self.assertEqual(store.data["relay"]["last_error"], "boom")
        health.reset("relay")
        self.assertEqual(store.cleared, ["relay"])
        self.assertNotIn("relay", store.data)
        health.record("relay", True)
        health.reset()
        self.assertEqual(store.cleared, ["relay", None])
        self.assertEqual(store.data, {})

    def test_a_broken_store_never_blocks_drawing(self):
        health = Health(store=BrokenStore())
        self.assertEqual(health.snapshot(), {})
        health.record("relay", True, elapsed=1)
        self.assertEqual(health.entry("relay")["attempts"], 1)
        health.reset("relay")
        health.reset()


class KeyTests(unittest.TestCase):
    """当前密钥列表与旧标量字段的拒读边界。"""

    def test_retired_scalar_key_is_not_loaded_or_converted(self):
        raw = {"id": "relay", "base_url": URL, "api_key": "synthetic-obsolete"}
        original = dict(raw)
        loaded = load_connections(config([raw]))
        self.assertEqual(loaded[0]["keys"], [])
        self.assertNotIn("api_key", loaded[0])
        self.assertEqual(raw, original)

    def test_keys_are_trimmed_deduped_and_blank_rows_dropped(self):
        loaded = load_connections(
            config([entry("relay", keys=[" k1 ", "", "k2", "k1", "   "])])
        )
        self.assertEqual(loaded[0]["keys"], ["k1", "k2"])

    def test_eight_keys_are_accepted_and_nine_are_not(self):
        loaded = load_connections(
            config([entry("relay", keys=[f"k{index}" for index in range(8)])])
        )
        self.assertEqual(len(loaded[0]["keys"]), 8)
        with self.assertRaisesRegex(ValueError, "最多填 8 个密钥"):
            load_connections(config([entry("relay", keys=[f"k{index}" for index in range(9)])]))

    def test_repeating_one_key_does_not_fill_the_limit(self):
        loaded = load_connections(config([entry("relay", keys=["same"] * 20)]))
        self.assertEqual(loaded[0]["keys"], ["same"])

    def test_keys_must_be_a_list(self):
        for raw in ("one", 3, {"a": 1}):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "密钥需为列表"):
                load_connections(config([entry("relay", keys=raw)]))

    def test_key_elements_must_be_strings(self):
        for raw in (["k1", 2], [None], [["nested"]]):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "密钥需为列表"):
                load_connections(config([entry("relay", keys=raw)]))

    def test_each_key_is_at_most_four_hundred_characters(self):
        loaded = load_connections(config([entry("relay", keys=["k" * 400])]))
        self.assertEqual(len(loaded[0]["keys"][0]), 400)
        with self.assertRaisesRegex(ValueError, "的密钥过长"):
            load_connections(config([entry("relay", keys=["k", "x" * 401])]))

    def test_an_empty_list_is_a_connection_without_keys(self):
        loaded = load_connections(config([entry("relay", keys=[])]))
        self.assertEqual(loaded[0]["keys"], [])

    def test_keys_win_over_a_leftover_legacy_field(self):
        loaded = load_connections(
            config([{"id": "relay", "base_url": URL, "api_key": "old", "keys": ["new"]}])
        )
        self.assertEqual(loaded[0]["keys"], ["new"])


class ProxyTests(unittest.TestCase):
    """Per-connection HTTP proxy addresses."""

    def test_an_empty_proxy_means_a_direct_call(self):
        for value in ("", "   ", None):
            with self.subTest(value=value):
                loaded = load_connections(config([entry("relay", proxy=value)]))
                self.assertEqual(loaded[0]["proxy"], "")

    def test_http_and_https_proxies_keep_credentials_and_ports(self):
        for value in (
            "http://127.0.0.1:7890",
            "https://proxy.example.com",
            "https://user:pw@proxy.example.com:8443",
        ):
            with self.subTest(value=value):
                loaded = load_connections(config([entry("relay", proxy=value)]))
                self.assertEqual(loaded[0]["proxy"], value)

    def test_other_schemes_and_bare_addresses_are_rejected(self):
        for value in (
            "socks5://127.0.0.1:1080",
            "ftp://proxy.example.com",
            "proxy.example.com:8080",
            "http://",
        ):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "代理地址需为 http\\(s\\) 开头"
            ):
                load_connections(config([entry("relay", proxy=value)]))

    def test_the_proxy_survives_a_round_trip(self):
        entries = [entry("relay", keys=["k1"], proxy="http://127.0.0.1:7890")]
        dumped = dump_connections(entries)
        self.assertEqual(json.loads(dumped)[0]["proxy"], "http://127.0.0.1:7890")
        self.assertEqual(dump_connections(load_connections({"connections": dumped})), dumped)


class KeyCooldownTests(unittest.TestCase):
    """Key fingerprints and their cooldown map inside the health ledger."""

    def fingerprint(self, key="k1"):
        return providers.key_fingerprint(key)

    def test_a_fingerprint_is_short_stable_and_key_specific(self):
        value = providers.key_fingerprint("k1")
        self.assertRegex(value, r"^[0-9a-f]{12}$")
        self.assertEqual(value, providers.key_fingerprint("k1"))
        self.assertNotEqual(value, providers.key_fingerprint("k2"))
        self.assertEqual(providers.key_fingerprint(None), providers.key_fingerprint(""))

    def test_cooling_a_key_defaults_to_ten_minutes(self):
        health = Health(store=Store())
        self.assertTrue(health.cool_key("relay", self.fingerprint()))
        self.assertAlmostEqual(health.key_cooling("relay", self.fingerprint()), 600, delta=5)
        self.assertGreater(health.entry("relay")["key_cooling"][self.fingerprint()], time.time())

    def test_a_cooling_key_comes_back_after_the_window(self):
        health = Health()
        health.cool_key("relay", self.fingerprint(), 600)
        with mock.patch(
            "kira_plugin_nai_studio.core.providers.time.time",
            return_value=time.time() + 601,
        ):
            self.assertEqual(health.key_cooling("relay", self.fingerprint()), 0)
            self.assertNotIn(self.fingerprint(), health.entry("relay")["key_cooling"])

    def test_unknown_and_blank_fingerprints_are_never_cooling(self):
        health = Health()
        self.assertEqual(health.key_cooling("relay", "nope"), 0)
        self.assertEqual(health.key_cooling("missing", self.fingerprint()), 0)
        self.assertFalse(health.cool_key("relay", ""))
        self.assertFalse(health.cool_key("relay", None))

    def test_cooldowns_survive_a_new_health_instance(self):
        store = Store()
        Health(store=store).cool_key("relay", self.fingerprint())
        fresh = Health(store=store)
        self.assertAlmostEqual(fresh.key_cooling("relay", self.fingerprint()), 600, delta=5)

    def test_partial_stats_without_the_field_still_load(self):
        store = Store()
        store.data["relay"] = state(attempts=2)
        health = Health(store=store)
        self.assertEqual(health.entry("relay")["key_cooling"], {})
        self.assertEqual(health.snapshot()["relay"]["attempts"], 2)

    def test_the_snapshot_hides_the_internal_field(self):
        health = Health()
        health.cool_key("relay", self.fingerprint())
        self.assertNotIn("key_cooling", health.snapshot()["relay"])

    def test_connection_counters_survive_a_key_cooldown(self):
        health = Health()
        health.record("relay", False, error="down")
        health.cool_key("relay", self.fingerprint())
        self.assertEqual(health.entry("relay")["attempts"], 1)
        health.record("relay", True)
        self.assertEqual(health.entry("relay")["attempts"], 2)
        self.assertIn(self.fingerprint(), health.entry("relay")["key_cooling"])

    def test_reset_forgets_the_cooldowns_with_the_row(self):
        store = Store()
        health = Health(store=store)
        health.cool_key("relay", self.fingerprint())
        health.reset("relay")
        self.assertEqual(health.key_cooling("relay", self.fingerprint()), 0)
        self.assertNotIn("relay", store.data)


