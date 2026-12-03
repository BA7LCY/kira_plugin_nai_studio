"""Connection list parsing and runtime health bookkeeping.

Kira's settings schema can only express scalar fields, so the ordered
connection list travels as a compact JSON string. Everything that reads it
goes through this module so validation lives in one place.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from core.plugin import logger

MAX_CONNECTIONS = 12
MAX_KEYS = 8
KEY_LIMIT = 400
KEY_COOLDOWN = 600
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
# Two kinds of account, three wire shapes: the official API and a third-party
# relay that either speaks the native image API or the OpenAI-compatible one.
PROTOCOLS = ("openai", "novelai", "native")
OPENAI_SUFFIX = "/v1"
NATIVE_SUFFIXES = ("/native", "/ai")
NOVELAI_DOMAIN = re.compile(r"(?:^|\.)novelai\.net$", re.IGNORECASE)


def _text(value, limit):
    return isinstance(value, str) and len(value) <= limit


def _hostname(value):
    """Host of a URL or bare authority, without user info or port.

    Detection has to survive an address typed without a scheme, which
    urlsplit reads as one long scheme, so the raw text is split by hand then.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    host = urlsplit(text).hostname or ""
    if not host and "://" not in text:
        authority = re.split(r"[/?#]", text, maxsplit=1)[0].rsplit("@", 1)[-1]
        host = "" if authority.startswith("[") else authority.split(":", 1)[0]
    return host.strip().rstrip(".").lower()


def detect_protocol(base_url):
    """Official NovelAI protocol for novelai.net and its subdomains, else OpenAI.

    The official host serves a different wire format from every relay, and its
    own subdomains are easy to mistype into the address box, so the protocol
    follows the address unless the connection names one explicitly.
    """
    return "novelai" if NOVELAI_DOMAIN.search(_hostname(base_url)) else "openai"


def _url_ok(value):
    url = urlsplit(value)
    return (
        url.scheme in {"http", "https"}
        and bool(url.hostname)
        and not url.username
        and not url.password
        and not url.query
        and not url.fragment
    )


def _proxy_ok(value):
    """An HTTP(S) proxy address; credentials and a port are allowed."""
    url = urlsplit(value)
    return (
        url.scheme in {"http", "https"}
        and bool(url.hostname)
        and not url.query
        and not url.fragment
    )


def key_fingerprint(key):
    """Short stable id for one key, so logs and the ledger never hold the secret."""
    return hashlib.sha256(str(key or "").encode("utf-8")).hexdigest()[:12]


def _keys(entry, name):
    """只读取当前密钥列表，去掉空行和重复项，并保留首次出现顺序。"""
    raw = entry.get("keys", [])
    if not isinstance(raw, list):
        raise ValueError(f"{name} 的密钥需为列表")
    result = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"{name} 的密钥需为列表")
        key = item.strip()
        if not key:
            continue
        if len(key) > KEY_LIMIT:
            raise ValueError(f"{name} 的密钥过长")
        if key not in result:
            result.append(key)
    if len(result) > MAX_KEYS:
        raise ValueError(f"{name} 最多填 {MAX_KEYS} 个密钥")
    return result


def endpoint_kind(base_url):
    """按地址结尾识别接口：/v1 为 OpenAI，/native 或 /ai 为原生。"""
    text = str(base_url or "").strip().rstrip("/").lower()
    if text.endswith(OPENAI_SUFFIX):
        return "openai"
    if text.endswith(NATIVE_SUFFIXES):
        return "native"
    return ""


def _clean(entry):
    """Validate one connection; raises ValueError with a user-facing reason."""
    if not isinstance(entry, dict):
        raise ValueError("连接需为对象")
    identifier = str(entry.get("id", "")).strip().lower()
    if not ID_PATTERN.match(identifier):
        raise ValueError(f"连接 id 无效：{identifier or '空'}")
    name = str(entry.get("name", "")).strip() or identifier
    if not _text(name, 40):
        raise ValueError(f"{identifier} 的名称过长")
    protocol = str(entry.get("protocol", "") or "").strip().lower()
    if protocol and protocol not in PROTOCOLS:
        raise ValueError(f"{name} 的接口类型无效")
    base_url = str(entry.get("base_url", "")).strip()
    if base_url and not _url_ok(base_url):
        raise ValueError(f"{name} 的地址需为不含账号、查询或片段的 HTTP(S) 地址")
    base_url = base_url.rstrip("/")
    # An address on novelai.net is the official API whatever its subdomain,
    # port or spelling, and the official shape needs no address at all.
    if base_url and NOVELAI_DOMAIN.search(_hostname(base_url)):
        protocol, base_url = "novelai", ""
    if not protocol:
        protocol = endpoint_kind(base_url) or "openai"
    if protocol == "novelai" and base_url:
        raise ValueError(f"{name} 的官方接口不用填地址，第三方原生接口请选择 native")
    if protocol != "novelai":
        if not base_url:
            raise ValueError(f"{name} 缺少接口地址，第三方地址要写到 /v1、/native 或 /ai")
        kind = endpoint_kind(base_url)
        if not kind:
            raise ValueError(f"{name} 的第三方地址要写到 /v1、/native 或 /ai")
        if kind != protocol:
            raise ValueError(
                f"{name} 的地址和接口类型对不上：/v1 是 OpenAI 兼容，"
                "/native 和 /ai 是 NovelAI 原生"
            )
    keys = _keys(entry, name)
    proxy = str(entry.get("proxy", "") or "").strip()
    if proxy and not _proxy_ok(proxy):
        raise ValueError(f"{name} 的代理地址需为 http(s) 开头")
    stream = entry.get("stream", False)
    if type(stream) is not bool:
        raise ValueError(f"{name} 的流式开关需为布尔值")
    cost_limit = entry.get("cost_limit", True)
    if type(cost_limit) is not bool:
        raise ValueError(f"{name} 的成本控制开关需为布尔值")
    return {
        "id": identifier,
        "name": name[:40],
        "protocol": protocol,
        "base_url": base_url,
        "keys": keys,
        "proxy": proxy,
        "stream": stream,
        "cost_limit": cost_limit,
    }


def _dedupe(entries):
    seen, result = set(), []
    for entry in entries:
        if entry["id"] in seen:
            raise ValueError(f"连接 id 重复：{entry['id']}")
        seen.add(entry["id"])
        result.append(entry)
    return result


def load_connections(config):
    """Return the validated connection list from the connection section."""
    raw = config.get("connections")
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except ValueError as exc:
            raise ValueError("连接列表不是有效 JSON") from exc
    if isinstance(raw, dict):
        raw = []
    if not isinstance(raw, list):
        raise ValueError("连接列表需为数组")
    if len(raw) > MAX_CONNECTIONS:
        raise ValueError(f"最多 {MAX_CONNECTIONS} 条连接")
    return _dedupe([_clean(entry) for entry in raw])


def dump_connections(entries):
    return json.dumps(_dedupe([_clean(entry) for entry in entries]), ensure_ascii=False)


def load_chain(config, entries):
    """Ordered ids to try. Unknown ids are dropped, blanks mean "all"."""
    raw = config.get("chain")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except ValueError as exc:
            raise ValueError("连接顺序不是有效 JSON") from exc
    if isinstance(raw, dict) or not isinstance(raw, list):
        raw = []
    known = {entry["id"] for entry in entries}
    order = [str(item) for item in raw if str(item) in known]
    if not order:
        order = [entry["id"] for entry in entries]
    # A saved chain that lost its last member still needs every connection to
    # stay reachable, otherwise a typo would silently disable a relay.
    for entry in entries:
        if entry["id"] not in order:
            order.append(entry["id"])
    return order


def dump_chain(order, entries):
    known = {entry["id"] for entry in entries}
    return json.dumps([item for item in order if item in known], ensure_ascii=False)


# 每条连接的初始计数；部分字段缺失或数据损坏时仍可安全读取。
EMPTY_STATS = {
    "attempts": 0,
    "successes": 0,
    "consecutive": 0,
    "cooling_until": 0.0,
    "last_at": 0.0,
    "last_error": "",
    "latency": [],
}


def _count(value):
    """Non-negative integer counter, tolerating junk stored by hand."""
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _seconds(value):
    """Non-negative timestamp, tolerating junk stored by hand."""
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


def _samples(value):
    """Latency ring contents as floats; a non-list degrades to empty."""
    if not isinstance(value, (list, tuple)):
        return []
    result = []
    for item in value:
        try:
            result.append(float(item))
        except (TypeError, ValueError):
            continue
    return result


def _cooling_map(value):
    """Fingerprint -> deadline map, dropping junk and deadlines already past.

    Key cooldowns live inside a connection's row so one save keeps counters and
    benches together; an older row without the field simply yields an empty map.
    """
    if not isinstance(value, dict):
        return {}
    now = time.time()
    result = {}
    for fingerprint, deadline in value.items():
        at = _seconds(deadline)
        if isinstance(fingerprint, str) and fingerprint and at > now:
            result[fingerprint] = at
    return result


@dataclass
class Health:
    """Per-connection runtime counters kept outside the config document.

    ``cooling_until`` is a wall-clock deadline so a restart keeps the breaker
    honest; latency samples are a short ring because only the percentiles
    shown in the page matter.
    """

    store: object = None
    threshold: int = 3
    cooldown: int = 120
    samples: int = 20
    _data: dict = field(default_factory=dict)
    _loaded: bool = False
    _loaded_from: object = None

    def configure(self, threshold, cooldown):
        self.threshold = max(1, int(threshold))
        self.cooldown = max(0, int(cooldown))

    def _load(self):
        # A Health built before the data directory exists must pick the ledger up
        # once it is attached instead of freezing an empty snapshot forever.
        if self._loaded and self._loaded_from is self.store:
            return
        if self.store is None:
            return
        self._loaded = True
        self._loaded_from = self.store
        try:
            loaded = self.store.provider_stats()
        except Exception as exc:  # a broken cache must not block drawing
            logger.warning("provider stats load failed: %s", exc)
            loaded = {}
        self._data = loaded if isinstance(loaded, dict) else {}

    def snapshot(self):
        """读取计数并计算成功率，避免缓存字段与实际计数不一致。"""
        self._load()
        result = {}
        for key, value in self._data.items():
            item = dict(value) if isinstance(value, dict) else {}
            attempts = _count(item.get("attempts"))
            successes = _count(item.get("successes"))
            item["attempts"] = attempts
            item["successes"] = successes
            item["rate"] = round(successes / attempts, 4) if attempts else 0.0
            # Key cooldowns are an implementation detail of rotation; the page
            # reads fixed fields and must not see the ledger grow a nested map.
            item.pop("key_cooling", None)
            result[key] = item
        return result

    def entry(self, identifier):
        """缺失或损坏字段使用安全默认值，并独立复制可修改的延迟列表。"""
        self._load()
        stored = self._data.get(identifier)
        data = {**EMPTY_STATS, "latency": []}
        if isinstance(stored, dict):
            data.update({key: stored[key] for key in EMPTY_STATS if key in stored})
        data["attempts"] = _count(data["attempts"])
        data["successes"] = _count(data["successes"])
        data["consecutive"] = _count(data["consecutive"])
        data["cooling_until"] = _seconds(data["cooling_until"])
        data["last_at"] = _seconds(data["last_at"])
        data["last_error"] = str(data["last_error"] or "")[:300]
        data["latency"] = _samples(data["latency"])
        data["key_cooling"] = _cooling_map(
            stored.get("key_cooling") if isinstance(stored, dict) else None
        )
        self._data[identifier] = data
        return data

    def cooling(self, identifier):
        self._load()
        stored = self._data.get(identifier)
        deadline = stored.get("cooling_until", 0.0) if isinstance(stored, dict) else 0.0
        return max(0.0, _seconds(deadline) - time.time())

    def available(self, identifier):
        return self.cooling(identifier) <= 0

    def key_cooling(self, identifier, fingerprint):
        """Seconds before one key may be tried again; zero means usable now."""
        self._load()
        stored = self._data.get(identifier)
        cooling = stored.get("key_cooling") if isinstance(stored, dict) else None
        if not isinstance(cooling, dict):
            return 0.0
        return max(0.0, _seconds(cooling.get(fingerprint, 0.0)) - time.time())

    def cool_key(self, identifier, fingerprint, seconds=KEY_COOLDOWN):
        """Bench one rejected key without touching the connection's counters.

        The row is re-read through :meth:`entry` so a cooldown never clobbers
        counters written in the meantime, and every deadline stays in the same
        row as the breaker so a restart does not retry a key a provider refused.
        """
        if not fingerprint:
            return False
        try:
            data = self.entry(identifier)
            cooling = data.get("key_cooling")
            if not isinstance(cooling, dict):
                cooling = {}
            cooling[fingerprint] = time.time() + max(0.0, float(seconds))
            data["key_cooling"] = cooling
            self._save(identifier, data)
            return True
        except Exception as exc:  # noqa: BLE001 - telemetry must never fail a request
            logger.warning("provider key cooldown failed: %s", exc)
            return False

    def record(self, identifier, ok, elapsed=None, error="", *, breaker=True):
        """Count one attempt with the time it took; never raises.

        Telemetry must stay out of the generation path: a cache that cannot be
        read or written downgrades to in-memory counters instead of failing the
        request the user is waiting for. ``breaker=False`` keeps the attempt in
        the rate and latency history without striking the breaker, which is how
        a retry inside one request is told apart from a separate failed request.
        """
        try:
            data = self.entry(identifier)
            data["attempts"] += 1
            data["last_at"] = time.time()
            if ok:
                data["successes"] += 1
                data["consecutive"] = 0
                data["cooling_until"] = 0.0
                data["last_error"] = ""
            else:
                data["last_error"] = str(error)[:300]
                if breaker:
                    data["consecutive"] += 1
                    if data["consecutive"] >= self.threshold and self.cooldown:
                        data["cooling_until"] = time.time() + self.cooldown
            if elapsed is not None:
                data["latency"].append(round(float(elapsed), 3))
                del data["latency"][: -self.samples]
            self._save(identifier, data)
            return data
        except Exception as exc:  # noqa: BLE001 - telemetry must never fail a request
            logger.warning("provider stats record failed: %s", exc)
            return None

    def trip(self, identifier, error=""):
        """Strike the breaker for a request this connection could not serve.

        Retries are attempts, not requests: they belong in the rate and latency
        history, but the breaker should open after repeated requests fail, not
        after one request that happened to retry twice.
        """
        try:
            data = self.entry(identifier)
            data["last_at"] = time.time()
            if error:
                data["last_error"] = str(error)[:300]
            data["consecutive"] += 1
            if data["consecutive"] >= self.threshold and self.cooldown:
                data["cooling_until"] = time.time() + self.cooldown
            self._save(identifier, data)
            return data
        except Exception as exc:  # noqa: BLE001 - telemetry must never fail a request
            logger.warning("provider breaker record failed: %s", exc)
            return None

    def reset(self, identifier=None):
        self._load()
        if identifier is None:
            self._data.clear()
            save_all = getattr(self.store, "clear_provider_stats", None)
            if save_all:
                try:
                    save_all()
                except Exception as exc:
                    logger.warning("provider stats clear failed: %s", exc)
            return
        self._data.pop(identifier, None)
        clear = getattr(self.store, "clear_provider_stat", None)
        if clear:
            try:
                clear(identifier)
            except Exception as exc:
                logger.warning("provider stats clear failed: %s", exc)

    def _save(self, identifier, data):
        if self.store is None:
            return
        try:
            self.store.save_provider_stat(identifier, dict(data))
        except Exception as exc:
            logger.warning("provider stats save failed: %s", exc)

