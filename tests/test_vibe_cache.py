"""编码缓存回归只用本地存储和可控异步函数，不请求图片接口。"""

import asyncio
from dataclasses import replace
from functools import wraps

import pytest
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.vibe_cache import VibeEncodingCache, make_vibe_cache_key


def key(**changes):
    values = dict(owner="alice", data=b"image", model="nai4", information_extracted=0.9,
                  protocol="native", base_url="https://relay.example/native", provider_id="first")
    values.update(changes)
    return make_vibe_cache_key(**values)


def async_test(function):
    @wraps(function)
    def run(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))
    return run


class MemoryStore:
    def __init__(self):
        self.values = {}
        self.writes = 0

    def get_encoding(self, identity):
        return self.values.get(identity)

    def put_encoding(self, identity, encoding):
        self.writes += 1
        self.values[identity] = encoding


@pytest.mark.parametrize("changes", [
    {"owner": "bob"}, {"data": b"other"}, {"model": "nai5"}, {"model": "nai4c"},
    {"information_extracted": 0.8}, {"base_url": "https://other.example/native"},
    {"provider_id": "second"}, {"protocol": "novelai"}, {"encoding_version": "2"},
])
def test_every_encoding_boundary_changes_the_key(changes):
    assert key(**changes).fingerprint != key().fingerprint


def test_scope_contains_only_digest_and_trailing_slash_is_equivalent():
    assert key(base_url="https://relay.example/native/") == key()
    assert "relay.example" not in repr(key()) and "first" not in repr(key())
    assert key(information_extracted=1) == key(information_extracted=1.0)


@pytest.mark.parametrize("changes", [
    {"data": b""}, {"owner": ""}, {"model": "unknown"}, {"protocol": "openai"},
    {"information_extracted": True}, {"information_extracted": float("inf")},
    {"information_extracted": float("nan")}, {"information_extracted": 2**2000},
    {"base_url": "https://name:password@relay.example/native"},
    {"base_url": "https://relay.example/native?credential=placeholder"},
    {"base_url": "https://relay.example:invalid/native"}, {"encoding_version": ""},
])
def test_bad_keys_are_rejected_before_encoding(changes):
    with pytest.raises(ValueError):
        key(**changes)


def test_persistent_cache_survives_restart_and_honours_owner(tmp_path):
    images = Repository(tmp_path)
    store = AssetRepository(images.connect)
    store.put_encoding(key(), "encoded-one")
    restarted = AssetRepository(Repository(tmp_path).connect)
    assert restarted.get_encoding(key()) == "encoded-one"
    assert restarted.get_encoding(key(owner="bob")) is None
    assert restarted.get_encoding(replace(key(), encoding_version="next")) is None


def test_cache_eviction_is_bounded_and_keeps_recent_reads(tmp_path):
    images = Repository(tmp_path)
    ticks = iter(range(1, 100))
    store = AssetRepository(images.connect, clock=lambda: next(ticks), max_cache_entries=2, max_cache_bytes=8)
    first, second, third = key(data=b"1"), key(data=b"2"), key(data=b"3")
    store.put_encoding(first, "AAAA")
    store.put_encoding(second, "BBBB")
    assert store.get_encoding(first) == "AAAA"
    store.put_encoding(third, "CCCC")
    assert store.get_encoding(second) is None
    assert store.get_encoding(first) == "AAAA" and store.get_encoding(third) == "CCCC"
    with pytest.raises(ValueError, match="限制"):
        store.put_encoding(first, "X" * 9)


def test_corrupt_cache_is_discarded_without_returning_an_empty_encoding(tmp_path):
    images = Repository(tmp_path)
    store = AssetRepository(images.connect)
    store.put_encoding(key(), "valid")
    with images.connect() as db:
        db.execute("UPDATE vibe_encodings SET encoding='' WHERE id=?", (key().fingerprint,))
    assert store.get_encoding(key()) is None


@async_test
async def test_same_inflight_request_and_cached_request_encode_once():
    store = MemoryStore()
    cache = VibeEncodingCache(store)
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def encode():
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return "encoded"

    first = asyncio.create_task(cache.get_or_encode(key(), encode))
    await started.wait()
    second = asyncio.create_task(cache.get_or_encode(key(), encode))
    release.set()
    assert await first == await second == "encoded"
    assert await cache.get_or_encode(key(), encode) == "encoded"
    assert calls == store.writes == 1
    await cache.close()


@async_test
async def test_one_cancelled_waiter_does_not_repeat_or_cancel_shared_encoding():
    cache = VibeEncodingCache(MemoryStore())
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def encode():
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return "encoded"

    first = asyncio.create_task(cache.get_or_encode(key(), encode))
    await started.wait()
    second = asyncio.create_task(cache.get_or_encode(key(), encode))
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert await second == "encoded" and calls == 1
    await cache.close()


@async_test
async def test_failure_and_empty_output_are_not_cached_or_auto_retried():
    store = MemoryStore()
    cache = VibeEncodingCache(store)
    calls = 0

    async def failed():
        nonlocal calls
        calls += 1
        raise ValueError("encoder rejected input")

    for _ in range(2):
        with pytest.raises(ValueError, match="rejected"):
            await cache.get_or_encode(key(), failed)
    assert calls == 2 and store.writes == 0

    async def empty():
        return " "

    with pytest.raises(ValueError, match="为空"):
        await cache.get_or_encode(key(), empty)
    assert store.writes == 0
    await cache.close()


@async_test
async def test_close_cancels_and_waits_for_inflight_work():
    cache = VibeEncodingCache(MemoryStore())
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def encode():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    waiter = asyncio.create_task(cache.get_or_encode(key(), encode))
    await started.wait()
    await cache.close()
    assert cancelled.is_set()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    with pytest.raises(RuntimeError, match="关闭"):
        await cache.get_or_encode(key(), encode)
    await cache.close()


@async_test
async def test_cache_storage_failure_reports_warning_and_keeps_valid_result():
    class BrokenStore:
        def get_encoding(self, identity):
            raise OSError("unavailable")

        def put_encoding(self, identity, encoding):
            raise OSError("unavailable")

    warnings = []
    cache = VibeEncodingCache(BrokenStore(), on_error=warnings.append)
    calls = 0

    async def encode():
        nonlocal calls
        calls += 1
        return "encoded"

    assert await cache.get_or_encode(key(), encode) == "encoded"
    assert calls == 1 and warnings
    await cache.close()
