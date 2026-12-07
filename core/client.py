"""NAI HTTP transport, bounded response decoding and attachment normalization."""

from __future__ import annotations

import asyncio
import base64
import io
import ipaddress
import json
import logging
import math
import re
import secrets
import struct
import time
import zipfile
import zlib
from dataclasses import replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import aiohttp
from PIL import Image, ImageOps

from core.plugin import logger

from . import metadata, providers
from .accepted_diagnostics import record_after_accept
from .assets import valid_owner
from .domain import (
    AUGMENT_ACTIONS,
    AUGMENT_PROMPT_ACTIONS,
    AUGMENT_VARIANTS,
    ImageRequest,
    character_prompt,
    family,
    is_medium,
    model_id,
    precise_capabilities,
    quality_preset,
    strip_multi_character_uc,
    supports,
)
from .image_request_buffers import (
    encode_image,
    image_work,
    json_body,
    large_image_json,
    prepare_directors,
)
from .ports import EncodingCache
from .vibe_cache import make_vibe_cache_key

MAX_IMAGE = 24 * 1024 * 1024
# One job returns one picture, so only a handful of archive entries can ever be
# useful; the cap stops a hostile archive from making the plugin decode hundreds
# of entries just to keep the first one.
MAX_IMAGES = 32
# 总条目与声明/实际展开预算都包含垃圾文件，不以成功图数代替。
MAX_ARCHIVE_ENTRIES = 128
MAX_ARCHIVE_BYTES = 48 * 1024 * 1024
MAX_ARCHIVE_DIRECTORY = 256 * 1024
# 去背景最省事的失败方式是回一张“已经抠完”的空图：状态是 200、也是透明
# PNG，存进图库却什么都没有。抠图至少要保住原来的大小并留着人物，两条都不
# 成立就算这家没交出图片，换下一家再做一次。
CUTOUT_MIN_SCALE = 0.6
CUTOUT_MIN_CONTENT = 0.05
# 这些响应明确拒绝本次请求；超时、冲突与服务端故障不证明未生成。
UNACCEPTED_STATUSES = frozenset({400, 401, 402, 403, 404, 405, 413, 415, 422, 429})
OFFICIAL_NOVELAI_URL = "https://image.novelai.net"
UPSCALE_MODEL = "nai-diffusion-5-curated"
UPSCALE_ENDPOINT = "/ai/upscale"
# The official "director" picture tools share one endpoint; the request part
# names which of them runs.
AUGMENT_ENDPOINT = "/ai/augment-image"
# Vibe Transfer pictures are encoded server-side before they ride along in the
# generate body; the official endpoint takes one multipart image at a time.
VIBE_ENDPOINT = "/ai/encode-vibe"
# Encoding is a small helper request, not a generation, so it gets its own
# budget: a relay that does not implement the endpoint has to be abandoned long
# before the generation timeout (300 s by default) runs out.
VIBE_TIMEOUT = 20
# A key the endpoint rejected is benched for ten minutes: long enough that a
# revoked key stops costing every second request, short enough that a corrected
# quota does not need a restart. The window lives in providers so the ledger
# and the router cannot disagree about it.
KEY_COOLDOWN = providers.KEY_COOLDOWN
# 余额和延迟都是诊断，不是出图：每家最多等十秒，查不到就换下一家，既不写
# 健康账本也不熔断，免得一次查询把还能出图的连接停掉。
DIAGNOSTIC_TIMEOUT = 10
SUBSCRIPTION_ENDPOINT = "/user/subscription"
# 余额只有几个数字，这个上限只为挡住伪装成 200 的错误页。
DIAGNOSTIC_BODY = 64 * 1024
# One "cost control" unit: a standard text-to-image request is billed by the
# tier it fits in, and 1 MP itself (1024×1024) is still inside the cheap tier,
# so the shrink only starts above it. Relays accept exactly this boundary as a
# normal size, which a value like 960×1024 no longer is.
COST_PIXELS = 1_048_576
# A relay that refuses a size usually lists the ones it takes; only those
# messages are worth reading numbers out of.
SIZE_PATTERN = re.compile(r"(\d{2,4})\s*[x×*]\s*(\d{2,4})")
SIZE_WORDS = ("size", "尺寸", "分辨率", "resolution", "dimension")


def fit_cost(width: int, height: int) -> tuple[int, int]:
    """Shrink a size over COST_PIXELS, scaling both sides by one ratio."""
    if width * height <= COST_PIXELS:
        return width, height
    scale = (COST_PIXELS / float(width * height)) ** 0.5
    fitted = (width, height)
    # 两边吸到 64 网格时四舍五入偶尔会刚好越过上限，就把比例再收一点重算；
    # 绝不只砍一边，否则 1024×1024 会变成 960×1024 这种既不成比例、中转也不
    # 一定认的尺寸。
    for _ in range(8):
        fitted = tuple(
            max(64, int(value * scale / 64 + 0.5) * 64) for value in (width, height)
        )
        if fitted[0] * fitted[1] <= COST_PIXELS:
            break
        scale *= 0.99
    return fitted[0], fitted[1]


def offered_sizes(body: bytes) -> tuple[tuple[int, int], ...]:
    """Sizes a relay lists in its rejection message, in the order it gave them."""
    text = body[:4000].decode("utf-8", "replace")
    message = text
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        nested = data.get("error")
        holder = nested if isinstance(nested, dict) else data
        message = str(holder.get("message") or "") or (
            nested if isinstance(nested, str) else ""
        ) or text
    if not any(word in message.casefold() for word in SIZE_WORDS):
        return ()
    sizes: list[tuple[int, int]] = []
    for width, height in SIZE_PATTERN.findall(message):
        pair = (int(width), int(height))
        # 只认像出图尺寸的数字：64 网格、不超过官方上限；别把版本号或
        # 请求编号里的数字当成尺寸。
        if pair in sizes or min(pair) < 64 or max(pair) > 4096:
            continue
        if pair[0] % 64 or pair[1] % 64:
            continue
        sizes.append(pair)
    return tuple(sizes) if len(sizes) > 1 else ()


def size_snap(
    width: int, height: int, sizes, *, limit: int | None = None
) -> tuple[int, int] | None:
    """Pick the listed size closest in shape, preferring one inside the cost cap."""
    # 拒绝信息里通常先回显我们送的那个尺寸，它当然不是可选项。
    options = tuple(pair for pair in (sizes or ()) if pair != (width, height))
    if not options:
        return None
    if limit:
        options = tuple(pair for pair in options if pair[0] * pair[1] <= limit)
        # 一档都更贵就宁可不动：为了通过校验而加价，用户没答应。
        if not options:
            return None
    target = math.log(width / height)

    def rank(pair):
        return (abs(math.log(pair[0] / pair[1]) - target), -pair[0] * pair[1])

    return min(options, key=rank)


def inpaint_model(model: str) -> str:
    """The inpainting checkpoint of the same family, never another generation."""
    return model if model.endswith("-inpainting") else f"{model}-inpainting"
BASE64_ALPHABET = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="
)
# Image-to-image is the one request where a too-high strength wrecks an
# otherwise fine picture, so a provider-side failure gets one calmer retry.
IMG2IMG_RETRY_STRENGTH = 0.6
# Only the 4.5 family implements Variety+; V5 dropped the parameter. A request
# that still asks for it on another family is sent without the field, and that
# skip is logged once per model instead of on every generation.
_VARIETY_SKIPPED: set[str] = set()


def note_variety_skip(model: str) -> None:
    if model in _VARIETY_SKIPPED:
        return
    _VARIETY_SKIPPED.add(model)
    logger.info("variety_plus not supported, skipped model=%s", model)


def retry_after(headers, *, now=None) -> float | None:
    """读取接口要求的等待秒数；没写或看不懂时返回 None。

    官方与部分中转会带 Retry-After，可写整数秒，也可写 HTTP 日期。这个值只
    决定同一家连接隔多久再试，最多等 91 秒，过长的等待比直接换一家还慢。
    """
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After")
    except AttributeError:
        return None
    if raw is None:
        try:
            raw = headers.get("retry-after")
        except AttributeError:
            return None
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            moment = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if moment is None:
            return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        seconds = (moment - current).total_seconds()
    if not math.isfinite(seconds):
        return None
    return min(max(seconds, 0.0), 91.0)


class RemoteError(RuntimeError):
    # Set when the failing attempt has already been counted in the health
    # ledger, so the fallback layer never counts the same failure twice.
    recorded = False

    def __init__(
        self,
        message: str,
        status=None,
        *,
        provider=None,
        fallback_from=None,
        hint=None,
        request_id=None,
        unaccepted=None,
        sizes=None,
        retry_after=None,
        retry_safe=None,
    ):
        super().__init__(message)
        self.status = status
        # 429 时接口自己要求的等待秒数；没写就是 None，由调用方按退避算。
        self.retry_after = retry_after
        self.provider = provider
        self.fallback_from = fallback_from
        self.hint = hint
        self.request_id = request_id
        # 接口拒绝尺寸时往往会列出它认的档位；生成层据此换一次尺寸再试。
        self.sizes = tuple(sizes or ())
        # 只有明确未受理才允许重发；下载等后处理错误可显式覆盖状态推断。
        self.unaccepted = status in UNACCEPTED_STATUSES if unaccepted is None else unaccepted is True
        # 未受理不代表值得自动重试：只有限流或连接未建立才给安全证据。
        self.retry_safe = self.unaccepted and (status == 429 if retry_safe is None else retry_safe is True)


ERROR_HINTS = (
    ("insufficient_user_quota", "接口余额不足"),
    ("recaptcha", "中转要求人机验证，无法直接出图"),
    ("invalid_api_key", "密钥无效"),
    ("model_not_found", "模型名不被这个接口支持"),
    ("no_available_channel", "中转没有可用渠道"),
    ("quota", "接口余额不足"),
)


def plain_excerpt(text):
    """一段能当提示看的纯文本；整页 HTML 说明不了什么，视为没有。"""
    stripped = text.strip()
    if not stripped or stripped.startswith("<"):
        return ""
    return " ".join(stripped.split())[:120]


# 上游经常把收到的密钥原样回显（「invalid api_key: sk-…」），而这段正文会进日志、
# 任务备注和健康账本；公开仓库里用户还会把报错贴到群里。回显前先按本次真正用到
# 的密钥逐字抹掉，再按常见的凭据写法兜一层，免得换个写法就漏。
_SECRET_FIELDS = (
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "api-key",
    "api_key",
    "apikey",
    "access-token",
    "access_token",
    "refresh-token",
    "refresh_token",
    "token",
    "secret",
    "password",
    "密钥",
    "令牌",
    "密码",
)
_HEADER_SECRET = re.compile(r"\b(Bearer|Basic|Token)\s+[^\s\"',;<>)]{4,}", re.I)
_FIELD_SECRET = re.compile(
    r"([\"']?(?:"
    + "|".join(re.escape(word) for word in _SECRET_FIELDS)
    # 值前面先排除 Bearer/Basic/Token 这类方案词，否则整条
    # 「Authorization: Bearer xxx」会被先当成字段值抹掉，剩下两个空白标记。
    + r")[\"']?\s*[:=]\s*)(?!Bearer\b|Basic\b|Token\b)"
    r"(\"[^\"]{4,}\"|'[^']{4,}'|[^\s,;}\]&]{4,})",
    re.I,
)


def redact(text, secrets=()):
    """抹掉一段文字里的凭据，其余内容原样保留。

    只替换本次请求用到的密钥和常见的凭据写法，所以「密钥无效」「额度不足」
    这类提示照样读得懂；宁可留着原话，也不把整段日志变成一串星号。
    """
    if isinstance(text, (bytes, bytearray, memoryview)):
        value = bytes(text).decode("utf-8", "replace")
    else:
        value = str(text or "")
    value = _HEADER_SECRET.sub(lambda match: f"{match.group(1)} [已隐藏]", value)
    value = _FIELD_SECRET.sub(lambda match: f"{match.group(1)}[已隐藏]", value)
    for secret in secrets:
        if not secret:
            continue
        if isinstance(secret, (bytes, bytearray, memoryview)):
            needle = bytes(secret).decode("utf-8", "replace")
        else:
            needle = str(secret)
        # 太短的串换掉会误伤正常文字，而真正的密钥不会这么短。
        if len(needle) >= 4:
            value = value.replace(needle, "[已隐藏]")
    return value


def error_hint(status, body, secrets=()):
    """一句能看懂的原因；密钥之类的凭据不会跟着出去。"""
    return redact(_hint_text(status, body), secrets)


def _hint_text(status, body):
    text = body[:2000].decode("utf-8", "replace")
    try:
        data = json.loads(text)
    except ValueError:
        # 网关常常只回一句纯文本错误码（例如 502: UPSTREAM_INVALID_RESPONSE），
        # 照抄出来比只说状态码有用；纯 HTML 页面跳过。
        detail = plain_excerpt(text)
        if detail.startswith(str(status)):
            detail = detail[len(str(status)):].lstrip(" :：，,;；")
        return f"HTTP {status}，{detail[:80]}" if detail else f"HTTP {status}"
    # A relay may answer with a JSON array or a bare string; reading it as an
    # object would raise inside the error path itself and hide the status.
    if not isinstance(data, dict):
        return f"HTTP {status}"
    nested = data.get("error")
    error = nested if isinstance(nested, dict) else data
    code = str(error.get("code") or error.get("type") or "")
    message = str(error.get("message") or "")
    # 简单错误字符串只用于匹配已知原因，不作为界面原文回显。
    classified = message or (nested if isinstance(nested, str) else "")
    haystack = f"{code} {classified}".casefold()
    for needle, label in ERROR_HINTS:
        if needle in haystack:
            return label
    if status in {502, 503, 504}:
        # 网关把上游的报错翻成自己的错误码时，那个码比「网关超时」更能说明问题。
        detail = code or message
        if detail:
            return f"HTTP {status}，{detail[:80]}"
        return f"HTTP {status}，网关超时或上游不可用"
    if status == 401:
        return f"HTTP {status}，密钥或额度问题"
    if status in {404, 405}:
        return "接口地址不对或没有这个接口"
    if message or code:
        return f"HTTP {status}，{(message or code)[:80]}"
    return f"HTTP {status}"


def request_id_from(response, body=None):
    """Extract the upstream request id a relay logs under.

    Headers win because a relay that mirrors the error body often re-emits its
    own request_id anyway; body lookup only reads the top level so a business
    "id" inside a nested object is never mistaken for a request id.
    """
    headers = response.headers
    for name in ("X-Request-Id", "X-Requestid", "Request-Id", "request_id"):
        value = headers.get(name)
        if value and str(value).strip():
            return str(value).strip()
    if body:
        try:
            data = json.loads(body[:2000].decode("utf-8", "replace"))
        except ValueError:
            return None
        if isinstance(data, dict):
            for key in ("request_id", "requestId"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return None


def vibe_sources(vibe_image) -> list[bytes]:
    """Pictures to use as vibe references, in the order they were supplied.

    One image and a sequence of images are both accepted, so a caller that
    gathered several attachments does not have to pick one itself; the first
    one listed is the one that is always used.
    """
    if vibe_image is None:
        return []
    if isinstance(vibe_image, (bytes, bytearray, memoryview)):
        return [bytes(vibe_image)]
    return [bytes(item) for item in vibe_image if item]


def vibe_encoding(body: bytes) -> str:
    """The `/ai/encode-vibe` answer as base64 text.

    The official endpoint answers with the raw encoding bytes, while a few
    relays hand back the same thing already base64-encoded or wrapped in a
    small JSON object. Anything empty is an error rather than a silently empty
    reference, because an empty string would make the server generate without
    the picture the user asked for.
    """
    text = body.decode("ascii", "ignore").strip()
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            for key in ("vibe", "encoding", "image", "data"):
                value = payload.get(key)
                if isinstance(value, str) and value:
                    return value.strip()
        raise RemoteError("参考图编码结果无法读取")
    if not body:
        raise RemoteError("参考图编码结果为空")
    # A text body that stays inside the base64 alphabet is already encoded;
    # binary output (the official shape) needs one more step.
    cleaned = text.strip().strip('"')
    if cleaned and BASE64_ALPHABET.issuperset(cleaned) and len(cleaned) % 4 == 0:
        return cleaned
    return base64.b64encode(body).decode("ascii")


def vibe_strengths(request, count: int) -> list[float]:
    """The strength to send for each encoded picture, aligned with the body.

    A newer request carries one entry per picture; an old single-picture job
    only has the scalar default, so it repeats for every picture in that job.
    """
    if count <= 0:
        return []
    wanted = request.effective_vibes()
    if len(wanted) == count:
        return [item.strength for item in wanted]
    return [request.vibe_strength] * count


def scaled_strengths(strengths) -> list[float]:
    """Official client-side scaling for a multi-vibe request.

    With two or more references whose absolute strengths add up to more than
    1 the official client divides every strength by that total, and the body
    also asks the server to normalize. Doing the same here keeps a relay that
    ignores the flag from over-applying the references.
    """
    values = list(strengths)
    if len(values) < 2:
        return values
    total = sum(abs(value) for value in values)
    if total <= 1:
        return values
    return [value / total for value in values]


async def read_response(response, limit):
    chunks = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        chunks.extend(chunk)
        if len(chunks) > limit:
            raise RemoteError("接口响应超出大小限制")
    return bytes(chunks)


def image_bytes(data: bytes, size=None):
    if len(data) > MAX_IMAGE:
        raise ValueError("图片超过 24 MB")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if (
                source.format not in {"PNG", "JPEG", "WEBP"}
                or source.width * source.height > 24000000
            ):
                raise ValueError("图片格式或分辨率不支持")
            source.load()
            result = ImageOps.exif_transpose(source).convert("RGB")
            if size:
                result = result.resize(size, Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            result.save(buffer, format="PNG")
            normalized = buffer.getvalue()
            if len(normalized) > MAX_IMAGE:
                raise ValueError("归一化图片超过 24 MB")
            return normalized
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("内容不是有效图片") from exc


def image_magic(data: bytes) -> bool:
    """True when the bytes start with a PNG, JPEG or WEBP signature."""
    return (
        data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith(b"\xff\xd8\xff")
        or (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def archive_limits(data):
    """先限中央目录，再建解析器，避免大量空条目先占用内存。"""
    offset = data.rfind(b"PK\x05\x06", max(0, len(data) - 65557))
    if offset < 0 or offset + 22 > len(data):
        raise ValueError("图片压缩包读不出来")
    _, disk, directory_disk, disk_entries, entries, size, _, comment = struct.unpack(
        "<4s4H2IH", data[offset : offset + 22]
    )
    if disk or directory_disk or disk_entries != entries or offset + 22 + comment != len(data):
        raise ValueError("图片压缩包读不出来")
    if entries > MAX_ARCHIVE_ENTRIES or size > MAX_ARCHIVE_DIRECTORY:
        raise ValueError("图片压缩包超过条目或目录预算")


def unwrap_images(data: bytes, *, first_only=False) -> list[bytes]:
    """按归档顺序保留图像原字节；垃圾只读签名前缀，首图模式不读后续项。"""
    if not data.startswith(b"PK"):
        return [data]
    archive_limits(data)
    images = []
    expanded = 0
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ARCHIVE_ENTRIES:
                raise ValueError("图片压缩包超过条目预算")
            if sum(entry.file_size for entry in entries) > MAX_ARCHIVE_BYTES:
                raise ValueError("图片压缩包超过展开预算")
            for entry in entries:
                if len(images) >= MAX_IMAGES:
                    break
                if entry.is_dir() or entry.file_size > MAX_IMAGE:
                    continue
                with archive.open(entry) as source:
                    prefix = source.read(12)
                    expanded += len(prefix)
                    if expanded > MAX_ARCHIVE_BYTES:
                        raise ValueError("图片压缩包超过展开预算")
                    if not image_magic(prefix):
                        continue
                    blob = bytearray(prefix)
                    while True:
                        part = source.read(min(64 * 1024, MAX_IMAGE - len(blob) + 1))
                        expanded += len(part)
                        if expanded > MAX_ARCHIVE_BYTES or len(blob) + len(part) > MAX_IMAGE:
                            raise ValueError("图片压缩包超过展开预算")
                        if not part:
                            break
                        blob.extend(part)
                    images.append(bytes(blob))
                if first_only:
                    break
    except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError, zlib.error) as exc:
        raise ValueError("图片压缩包读不出来") from exc
    if not images:
        raise ValueError("图片压缩包里没有图片")
    return images


def verify_image(data: bytes) -> bytes:
    """Check size, format and pixel count, returning the first picture.

    Whatever an endpoint sends back is what the user asked for, so a generated
    picture keeps its original encoding; only files the plugin resizes itself
    (reference images) go through :func:`image_bytes`. One job produces one
    picture, so a multi-sample archive keeps its first entry.
    """
    original = data
    data = unwrap_images(data, first_only=True)[0]
    if len(data) > MAX_IMAGE:
        raise ValueError("图片超过 24 MB")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if (
                source.format not in {"PNG", "JPEG", "WEBP"}
                or source.width * source.height > 24000000
            ):
                raise ValueError("图片格式或分辨率不支持")
            source.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("内容不是有效图片") from exc
    if original.startswith(b"PK"):
        # 只读已受预算限制的目录声明，不展开首图后的正文。
        with zipfile.ZipFile(io.BytesIO(original)) as archive:
            declared = sum(not entry.is_dir() and entry.file_size <= MAX_IMAGE
                           and entry.filename.casefold().endswith((".png", ".jpg", ".jpeg", ".webp"))
                           for entry in archive.infolist())
        if declared > 1:
            record_after_accept(logger, logging.WARNING,
                                "接口归档声明了 %d 个图文件，只核验第一张，其余未读取", declared)
    return data


def cutout_problem(pictures, width: int, height: int) -> str:
    """说清这一组去背景结果为什么不能用；能用就回空串。

    只查最少要成立的两件事：三张图都还是请求的画布大小，抠出来的那张还留着
    人物。透明占比不查——人物顶满整幅时，边缘本来就没有可去的背景。
    """
    if not pictures:
        return ""
    kept = total = 0
    for index, data in enumerate(pictures):
        try:
            with Image.open(io.BytesIO(data)) as source:
                source.load()
                got_width, got_height = source.size
                alpha = (
                    source.convert("RGBA").getchannel("A").histogram()
                    if index == 0
                    else None
                )
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError("抠图读不出来") from exc
        if (
            got_width < width * CUTOUT_MIN_SCALE
            or got_height < height * CUTOUT_MIN_SCALE
        ):
            return f"抠出来的第 {index + 1} 张只有 {got_width}×{got_height}"
        if alpha is not None:
            total = got_width * got_height
            # 第 0 档是全透明像素，其余 255 档都算留下了内容。
            kept = total - alpha[0]
    if total and kept / total < CUTOUT_MIN_CONTENT:
        return f"抠完只剩 {kept * 100 // total}% 的画面"
    return ""


def augment_defry(value) -> int:
    """Defry level of the emotion/colorize tools, clamped to the official 0–5."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, min(5, number))


def image_size(data: bytes):
    """Pixel size of an image, read without rewriting its bytes.

    A zip-wrapped response reports the size of its first picture, matching
    :func:`verify_image`.
    """
    with Image.open(io.BytesIO(unwrap_images(data, first_only=True)[0])) as image:
        return image.size


def screen_bytes(data: bytes, limit=1280):
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        image.thumbnail((limit, limit))
        buffer = io.BytesIO()
        # optimize=True re-encodes several times and costs seconds on large
        # previews; progressive keeps the transfer small enough instead.
        image.convert("RGB").save(
            buffer, format="JPEG", quality=82, optimize=False, progressive=True
        )
        return buffer.getvalue()


def thumbnail_bytes(data: bytes):
    with Image.open(io.BytesIO(data)) as source:
        source.thumbnail((480, 480))
        output = io.BytesIO()
        source.convert("RGB").save(output, format="WEBP", quality=84)
        return output.getvalue()


class PublicImages(aiohttp.resolver.DefaultResolver):
    async def resolve(self, host, port=0, family=0):
        resolved = await super().resolve(host, port, family)
        if any(not ipaddress.ip_address(row["host"]).is_global for row in resolved):
            raise ValueError("图片地址指向内网")
        return resolved


async def download(url: str):
    parts = urlsplit(url)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username
        or parts.password
    ):
        raise ValueError("图片 URL 无效")
    try:
        address = ipaddress.ip_address(parts.hostname)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise ValueError("图片地址指向内网")
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(resolver=PublicImages()),
        timeout=aiohttp.ClientTimeout(total=30),
    ) as session:
        # QQ and several CDNs answer 403 to a bare aiohttp agent.
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/png,image/jpeg,*/*;q=0.8",
        }
        async with session.get(url, allow_redirects=False, headers=headers) as response:
            if response.status != 200:
                raise RemoteError(
                    f"图片下载 HTTP {response.status}，没有重新生成", response.status,
                    unaccepted=False,
                )
            return await read_response(response, MAX_IMAGE)


def decode_objects(data: bytes):
    try:
        text = data.decode("utf-8-sig")
        if not text.lstrip().startswith(("data:", "event:", ":")):
            items = [json.loads(text)]
        else:
            items = []
            for event in re.split(r"\r?\n\r?\n", text):
                payload = "\n".join(
                    line[5:].lstrip() for line in event.splitlines() if line.startswith("data:")
                )
                if payload and payload != "[DONE]":
                    items.append(json.loads(payload))
        if any(not isinstance(item, dict) for item in items):
            raise ValueError
        return items
    except (UnicodeError, ValueError) as exc:
        raise RemoteError("接口结果不是有效 JSON / SSE") from exc


def text_content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            part.get("text", "")
            for part in value
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


class ImageClient:
    def __init__(self, config, health=None):
        self.config = config
        self.health = health if health is not None else providers.Health()
        self.health.configure(
            config.get("breaker_threshold", 3), config.get("breaker_cooldown", 120)
        )
        # Providers that already answered "no vibe encoder". Vibe encoding runs
        # before generation and would otherwise probe the same relay again for
        # every reference picture in the request.
        self._no_vibe: set[tuple[str, str]] = set()
        # Connections that answered infill with the base checkpoint instead of
        # a dedicated -inpainting model. Keep the suffix out of later retries.
        self._infill_base: set[str] = set()
        # Rotation cursor per connection: one step per request, so consecutive
        # requests start on different keys and the quota is spread across them.
        # Process-local on purpose — a restart may start anywhere in the ring.
        self._key_cursor: dict[str, int] = {}
        self._vibe_cache: EncodingCache | None = None
        # 多个出图任务可以并行等网络，但大图解码、转码和组包不同时抢内存。
        self._image_work_slot = asyncio.Lock()

    async def _image_work(self, function, *args, **kwargs):
        return await image_work(self._image_work_slot, function, *args, **kwargs)

    def bind_vibe_cache(self, cache: EncodingCache | None):
        """缓存由启动入口组装，任务归属由每次调用传入。"""
        self._vibe_cache = cache

    def forget_capabilities(self):
        """Drop per-connection probes; a saved config may point somewhere new."""
        self._no_vibe.clear()
        self._infill_base.clear()

    def bind_health(self, store):
        """Attach the persistent health ledger once the data dir is known."""
        self.health = providers.Health(store)
        self.health.configure(
            self.config.get("breaker_threshold", 3),
            self.config.get("breaker_cooldown", 120),
        )

    def vibe_timeout(self):
        """Seconds one ``/ai/encode-vibe`` call may take.

        Encoding is a helper request, so it must not inherit the generation
        budget: a relay without the endpoint has to be dropped in seconds.
        """
        raw = self.config.get("vibe_timeout", VIBE_TIMEOUT)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return float(VIBE_TIMEOUT)
        return max(0.1, min(value, 120.0))

    def connections(self, *, include_cooling=False):
        """Configured connections in attempt order: (id, protocol, url, keys, proxy).

        默认只列还没冷却的密钥，连接顺序就是配置顺序；被 401/403 拒掉的密钥
        排到后面，只有 ``include_cooling=True`` 才带上它们。

        冷却只决定先试谁，不是「一定不发」：全都在冷却时 route() 仍会按顺序
        试一遍，宁可再问一遍，也不能让用户这一次一张图都拿不到。拒绝是硬事实
        （重试也出不了图），熔断只是猜「这家可能不稳」，两者分开记。
        完全没有密钥的连接和以前一样被丢掉。
        """
        try:
            entries = providers.load_connections(self.config)
            order = providers.load_chain(self.config, entries)
        except ValueError:
            return []
        by_id = {entry["id"]: entry for entry in entries}
        result = []
        for identifier in order:
            entry = by_id.get(identifier)
            if not entry:
                continue
            url = entry["base_url"] or (
                OFFICIAL_NOVELAI_URL if entry["protocol"] == "novelai" else ""
            )
            if not url:
                continue
            keys = self._attempt_keys(identifier, entry["keys"], include_cooling)
            if not keys:
                continue
            result.append((entry["id"], entry["protocol"], url, keys, entry["proxy"]))
        return result

    def _attempt_keys(self, identifier, keys, include_cooling=False):
        """Keys of one connection: the healthy ones first, cooled ones last."""
        fresh, cooling = [], []
        for key in keys:
            fingerprint = providers.key_fingerprint(key)
            if self.health.key_cooling(identifier, fingerprint) > 0:
                cooling.append(key)
            else:
                fresh.append(key)
        return fresh + cooling if include_cooling else fresh

    def key_ring(self, name, keys):
        """Keys of one connection in the order this request should try them.

        The cursor steps once per request so two requests with the same config
        use different keys; the list is rotated rather than reordered so the
        user's order still decides who comes next inside one request.
        """
        if not keys:
            return []
        start = self._key_cursor.get(name, 0)
        self._key_cursor[name] = start + 1
        start %= len(keys)
        return keys[start:] + keys[:start]

    def cool_key(self, name, key, exc):
        """Bench the key an endpoint rejected; True when another one may work.

        A 401 is always about the credential. A 403 is ambiguous: relays use it
        both for a rejected key and for an endpoint or model the account may
        not use (upscaling on a generation-only relay, for example). Benching a
        working key for ten minutes there turns one unsupported call into a
        local outage, so a 403 only benches when the upstream text blames the
        key. A 429/5xx is about the endpoint and is left to the retry and
        fallback layers.
        """
        status = getattr(exc, "status", None)
        if status == 403:
            text = f"{getattr(exc, 'hint', '') or ''} {exc}".casefold()
            if not any(
                word in text
                for word in ("密钥", "凭证", "令牌", "key", "credential", "unauthor")
            ):
                return False
        elif status != 401:
            return False
        fingerprint = providers.key_fingerprint(key)
        self.health.cool_key(name, fingerprint, KEY_COOLDOWN)
        logger.info(
            "密钥冷却：connection=%s key=%s 状态=%s，换同连接的下一个密钥",
            name,
            fingerprint,
            exc.status,
        )
        return True

    def providers(self):
        # Diagnostic view kept for the providers page: one row per connection,
        # the first configured key stands in for the list.
        return [
            (name, url, keys[0])
            for name, _protocol, url, keys, _proxy in self.connections()
        ]

    def proxy_for(self, name):
        """HTTP proxy configured for one connection, empty for a direct call.

        Read per attempt instead of cached so a saved edit applies without
        rebuilding the client; unreadable config degrades to a direct call
        rather than failing a request that is already going out.
        """
        try:
            entries = providers.load_connections(self.config) if self.config else []
        except (TypeError, ValueError):
            return ""
        for entry in entries:
            if entry["id"] == name:
                return entry["proxy"]
        return ""

    def missing(self):
        return "还没有可用的图片接口，请到插件设置里添加一条连接并填上地址和密钥"

    def stream_for(self, name):
        for entry in providers.load_connections(self.config) if self.config else []:
            if entry["id"] == name:
                return bool(entry["stream"])
        return bool(self.config.get(f"{name}_stream", False))

    def cost_limit(self, name):
        """Whether one connection asked for pictures under 1 MP."""
        for entry in providers.load_connections(self.config) if self.config else []:
            if entry["id"] == name:
                return bool(entry.get("cost_limit", True))
        return True

    def first_cost_limit(self):
        """Cost setting of the connection that will be tried first."""
        entries = self.connections()
        return bool(entries) and self.cost_limit(entries[0][0])

    def any_cost_limit(self):
        """True when any usable connection asks for pictures under 1 MP."""
        return any(self.cost_limit(entry[0]) for entry in self.connections())

    def label(self, name):
        """Display name of a connection id, falling back to the id itself.

        错误提示和日志都给人看，内部 id（如 ``conn-2``）没有意义；只有配置里
        读不到名字时才退回 id，绝不因为改名失败而弄坏已经在出错的请求。
        """
        value = str(name or "")
        if not value:
            return ""
        try:
            entries = providers.load_connections(self.config) if self.config else []
        except (TypeError, ValueError):
            return value
        for entry in entries:
            if entry["id"] == value:
                return entry["name"] or value
        return value

    @staticmethod
    def endpoint(base_url, suffix):
        """Join one path, tolerating an address that names its API family.

        Third-party addresses end in ``/v1``, ``/native`` or ``/ai``. The first
        and last already appear in the paths this transport asks for, so they
        are family markers rather than real directories and are dropped before
        the join; ``/native`` is a real prefix and stays in place.
        """
        base = base_url.rstrip("/")
        lowered = base.lower()
        for tail in ("/v1", "/ai"):
            if lowered.endswith(tail):
                base = base[: -len(tail)]
                break
        return base + suffix

    async def post_once(
        self,
        name,
        base_url,
        key,
        suffix,
        payload,
        *,
        files=None,
        retries=2,
        timeout=None,
    ):
        """只有连接尚未建立或明确限流拒绝时重试；未知结果立即停链。"""
        endpoint = self.endpoint(base_url, suffix)
        parsed = urlsplit(endpoint)
        if (
            not key
            or parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
        ):
            raise ValueError(self.missing())
        budget = timeout if timeout is not None else self.config.get("timeout", 300)
        try:
            seconds = float(budget)
        except (TypeError, ValueError):
            # A hand-edited config must not break a request that would work.
            seconds = 300.0
        timeout = aiohttp.ClientTimeout(total=seconds)
        # The proxy belongs to this connection only; None means a direct call,
        # which is also what an empty field has always meant.
        proxy = self.proxy_for(name) or None
        buffered = (await self._image_work(json_body, payload, ensure_ascii=files is None)
                    if large_image_json(payload) else None)
        last_error = None
        for attempt in range(retries + 1):
            started = time.monotonic()
            try:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    if files is not None:
                        data = aiohttp.FormData()
                        request_part = (
                            aiohttp.payload.BytesPayload(buffered, content_type="application/json")
                            if buffered is not None else json.dumps(payload, ensure_ascii=False)
                        )
                        data.add_field("request", request_part, content_type="application/json")
                        for field, filename, content_type, blob in files:
                            data.add_field(
                                field,
                                blob,
                                filename=filename,
                                content_type=content_type,
                            )
                        async with session.post(
                            endpoint,
                            data=data,
                            headers={"Authorization": f"Bearer {key}"},
                            proxy=proxy,
                            allow_redirects=False,
                        ) as response:
                            return await self._read_response(response, name, key)
                    wire = {"data": buffered} if buffered is not None else {"json": payload}
                    async with session.post(
                        endpoint,
                        **wire,
                        headers={
                            "Authorization": f"Bearer {key}",
                            "Content-Type": "application/json",
                        },
                        proxy=proxy,
                        allow_redirects=False,
                    ) as response:
                        return await self._read_response(response, name, key)
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                unaccepted = isinstance(exc, aiohttp.ClientConnectorError)
                last_error = RemoteError(
                    "图片连接尚未建立" if unaccepted else "图片请求结果未知，可能已经出图",
                    provider=name, unaccepted=unaccepted, retry_safe=unaccepted,
                )
                self.failed(name, started, last_error)
                logger.warning(
                    "网络出错：provider=%s 异常=%s 第 %d 次",
                    self.label(name),
                    type(exc).__name__,
                    attempt + 1,
                )
                if unaccepted and attempt < retries:
                    await asyncio.sleep(2 ** attempt * 0.5)
                    continue
                self.tripped(name, last_error)
                raise last_error from exc
            except RemoteError as exc:
                last_error = exc
                self.failed(name, started, exc)
                if exc.unaccepted and exc.status == 429 and attempt < retries:
                    # 接口自己说了等多久就照它说的等，没说才用短退避。
                    wait = exc.retry_after if exc.retry_after is not None else 2 ** attempt * 0.5
                    logger.info(
                        "重试：provider=%s 第 %d 次，等待 %.1f 秒",
                        self.label(name),
                        attempt + 1,
                        wait,
                    )
                    await asyncio.sleep(wait)
                    continue
                # This request is abandoned: one breaker strike, however many
                # attempts it took.
                self.tripped(name, exc)
                raise
        final = RemoteError(
            "图片连接尚未建立",
            provider=name, unaccepted=True, retry_safe=True,
        )
        # Every attempt above already reached the ledger; the caller must not
        # count the exhausted hop again.
        self.tripped(name, last_error)
        final.recorded = True
        raise final from last_error

    def failed(self, name, started, exc):
        """Count one failed HTTP attempt, with the time it actually took."""
        self.health.record(
            name,
            False,
            elapsed=(time.monotonic() - started) * 1000,
            error=getattr(exc, "hint", "") or str(exc),
            breaker=False,
        )
        if isinstance(exc, RemoteError):
            exc.recorded = True

    def tripped(self, name, exc):
        """Strike the breaker once for a request this provider could not serve."""
        self.health.trip(name, getattr(exc, "hint", "") or str(exc))
        if isinstance(exc, RemoteError):
            exc.recorded = True

    def rejected(self, name, started, reason):
        """Count a 2xx attempt whose body the caller refused."""
        self.health.record(
            name,
            False,
            elapsed=(time.monotonic() - started) * 1000,
            error=reason,
        )

    async def _read_response(self, response, name, key=""):
        body = await read_response(response, 40 * 1024 * 1024)
        if response.status not in {200, 201}:
            # 这次请求的密钥是唯一确定会出现在正文里的凭据，逐字抹掉；其它
            # 常见写法由 redact 兜底，日志和用户看到的提示都从这里出去。
            secrets = (key,) if key else ()
            snippet = redact(body[:300], secrets)
            request_id = request_id_from(response, body)
            if request_id:
                logger.warning(
                    "接口返回：provider=%s 状态=%s request_id=%s 内容=%s",
                    self.label(name),
                    response.status,
                    request_id,
                    snippet,
                )
            else:
                logger.warning(
                    "接口返回：provider=%s 状态=%s 内容=%s",
                    self.label(name),
                    response.status,
                    snippet,
                )
            hint = error_hint(response.status, body, secrets)
            # The hint says what actually went wrong (额度不足, 密钥无效,
            # 上游超时); keeping it in the message means a single-connection
            # failure reads as a sentence instead of a bare status code.
            prefix = "" if hint.startswith("HTTP ") else f"HTTP {response.status}，"
            message = f"图片接口 {prefix}{hint}"
            if request_id:
                message += f"，request_id={request_id}"
                hint = f"{hint} (request_id={request_id})"
            raise RemoteError(
                message,
                response.status,
                hint=hint,
                request_id=request_id,
                sizes=offered_sizes(body),
                retry_after=retry_after(response.headers),
            )
        return body

    async def probe(self, base_url, key, protocol="openai", proxy=""):
        """Optional pre-route liveness check for one connection.

        An empty POST tells a live endpoint apart from a dead or incompatible
        address: 401/403 means the key is rejected, 404/405 means nothing
        speaks that protocol there. A 400/422 still proves the route exists.
        The connection's own proxy is used, so a probe never leaks around it.
        Returns True when the endpoint looks usable.
        """
        suffix = "/v1/images/generations" if protocol == "openai" else "/ai/generate-image"
        endpoint = self.endpoint(base_url, suffix)
        timeout = aiohttp.ClientTimeout(total=10)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {key}"},
                    proxy=proxy or None,
                ) as response:
                    if response.status in {401, 403, 404, 405}:
                        return False
                    return True
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False

    async def subscription(self):
        """任一连接查到的订阅余额，全都不支持时返回 None。

        余额是给人看的诊断：404/403、坏 JSON 或超时都静默换下一家，既不写健康
        账本也不熔断——这一家查不到余额，不等于它连出图都不行。连接顺序和
        route() 一致（健康的先问，冷却中的兜底），每家最多等十秒。
        """
        entries = self.connections(include_cooling=True)
        # 用户排的顺序先保持，冷却中的只是排到后面；一次查询要少等几次超时。
        entries.sort(key=lambda entry: not self.health.available(entry[0]))
        timeout = aiohttp.ClientTimeout(total=DIAGNOSTIC_TIMEOUT)
        for name, _protocol, base_url, keys, proxy in entries:
            endpoint = self.endpoint(base_url, SUBSCRIPTION_ENDPOINT)
            try:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(
                        endpoint,
                        headers={"Authorization": f"Bearer {keys[0]}"},
                        proxy=proxy or None,
                        allow_redirects=False,
                    ) as response:
                        if response.status != 200:
                            continue
                        body = await read_response(response, DIAGNOSTIC_BODY)
            except (aiohttp.ClientError, asyncio.TimeoutError, RemoteError):
                continue
            try:
                data = json.loads(body)
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            try:
                fixed = int(data["fixed"])
                purchased = int(data["purchased"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            return {
                "provider": self.label(name),
                "fixed": fixed,
                "purchased": purchased,
            }
        return None

    async def probe_detail(self, timeout=None):
        """逐家实测一次往返耗时，按毫秒从快到慢返回 (名字, 毫秒)。

        目标和地址完全照 probe() 来（同样的连接顺序、协议后缀和代理），只是把
        「通不通」换成「多快」：401/403/404/405 和网络异常都当失败跳过，那里
        本来就没有能用的图片接口，量出来的毫秒只会误导人。同样不写健康账本、
        不熔断，测速不该把还能出图的连接停掉。
        """
        # 和 probe() 一样默认十秒；调用方可以收紧，但不接受把一次测速拖到天荒
        # 地老，所以上限六十秒。
        seconds = float(DIAGNOSTIC_TIMEOUT)
        if timeout is not None:
            try:
                seconds = max(0.1, min(float(timeout), 60.0))
            except (TypeError, ValueError):
                seconds = float(DIAGNOSTIC_TIMEOUT)
        rows = []
        for name, protocol, base_url, keys, proxy in self.connections(include_cooling=True):
            suffix = (
                "/v1/images/generations" if protocol == "openai" else "/ai/generate-image"
            )
            endpoint = self.endpoint(base_url, suffix)
            started = time.monotonic()
            try:
                async with aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=seconds)
                ) as session:
                    async with session.post(
                        endpoint,
                        headers={"Authorization": f"Bearer {keys[0]}"},
                        proxy=proxy or None,
                    ) as response:
                        if response.status in {401, 403, 404, 405}:
                            continue
            except (aiohttp.ClientError, asyncio.TimeoutError):
                continue
            rows.append((self.label(name), round((time.monotonic() - started) * 1000)))
        rows.sort(key=lambda row: row[1])
        return rows

    async def route(self):
        """Connections to try right now, the healthiest first.

        熔断只决定先试谁：正在冷却的连接排到后面兜底，全部冷却时照样出图。
        连续失败几次不至于让用户彻底拿不到图，健康的那几家仍然先被用到。
        """
        entries = self.connections()
        if not entries:
            # 每一家的密钥都在冷却里：照样按顺序试一遍。冷却只决定先试谁，
            # 「请稍后再试」等于这一单一定没有图，而用户要的是图。
            entries = self.connections(include_cooling=True)
            if not entries:
                raise ValueError(self.missing())
            logger.warning(
                "所有密钥都在冷却中，仍然按顺序试一遍：%s",
                "、".join(entry[0] for entry in entries),
            )
        ready = [entry for entry in entries if self.health.available(entry[0])]
        resting = [entry for entry in entries if not self.health.available(entry[0])]
        if resting:
            logger.warning(
                "这些连接正在熔断冷却中，先试健康的，失败再轮到它们：%s",
                "、".join(entry[0] for entry in resting),
            )
        if not self.config.get("probe_relays"):
            return ready + resting
        kept = []
        for identifier, protocol, url, keys, proxy in ready:
            # One key is enough to answer a liveness check, and connections()
            # already dropped every key that is sitting out a cooldown.
            if protocol == "openai" and not await self.probe(url, keys[0], protocol, proxy):
                logger.warning("探活失败：provider=%s 跳过", self.label(identifier))
                self.health.record(identifier, False, error="探活失败")
                continue
            kept.append((identifier, protocol, url, keys, proxy))
        if not kept and not resting:
            raise ValueError("所有备用接口探活失败，请检查接口地址和密钥")
        return kept + resting

    async def post(self, suffix, payload, *, files=None, accept=None):
        """Attempt every provider; returns (body, provider, fallback_from).

        Failures are counted per attempt by :meth:`post_once`. Success is left
        to the caller because a 2xx only proves the connection answered: the
        body still has to pass whatever content check that caller owns, and a
        relay that returns an error page with status 200 must not look healthy
        in the ledger.

        ``accept`` 就是这份内容检查：它拿到 200 的字节后判断这一家到底有没有
        交出能用的图，不算就抛 RemoteError。这样「200 但回的是错误页」「放大了
        却没有变大」和传输失败一样换下一家，而不是把第一次 200 当成结果。
        """
        entries = await self.route()
        fallback_from = None
        hints = []
        all_unaccepted = True
        all_retry_safe = True
        longest_retry_after = 0.0
        for index, (name, _protocol, base_url, keys, _proxy) in enumerate(entries):
            ring = self.key_ring(name, keys)
            last = index == len(entries) - 1
            for position, key in enumerate(ring):
                started = time.monotonic()
                try:
                    body = await self.post_once(
                        name, base_url, key, suffix, payload, files=files
                    )
                    if accept is None:
                        return body, name, fallback_from
                    return await accept(body, name), name, fallback_from
                except RemoteError as exc:
                    all_unaccepted = all_unaccepted and exc.unaccepted
                    if isinstance(exc.retry_after, (int, float)) and math.isfinite(exc.retry_after):
                        longest_retry_after = max(longest_retry_after, exc.retry_after)
                    all_retry_safe = all_retry_safe and exc.retry_safe
                    if not exc.recorded:
                        self.health.record(
                            name,
                            False,
                            elapsed=(time.monotonic() - started) * 1000,
                            error=exc.hint or str(exc),
                        )
                    exc.provider, exc.fallback_from = name, fallback_from
                    # 没出图就换下一家，一路试到出图为止：这里要的是图片，不是
                    # “这家失败就结束”。失败的那家已经在上面进了账本。
                    # A rejected key is benched either way, so one bad
                    # credential never keeps its turn; its siblings get the
                    # request first, before the next provider is tried.
                    cooled = exc.unaccepted and self.cool_key(name, key, exc)
                    if cooled and position + 1 < len(ring):
                        continue
                    hints.append(f"{self.label(name)} {exc.hint or exc}")
                    if exc.request_id:
                        logger.warning(
                            "请求失败：provider=%s 原因=%s request_id=%s",
                            self.label(name),
                            exc.hint or exc,
                            exc.request_id,
                        )
                    else:
                        logger.warning(
                            "请求失败：provider=%s 原因=%s",
                            self.label(name),
                            exc.hint or exc,
                        )
                    if last:
                        exc.unaccepted = all_unaccepted
                        exc.retry_safe = all_retry_safe
                        if longest_retry_after > 0:
                            exc.retry_after = longest_retry_after
                        if len(entries) > 1:
                            exc.args = (
                                f"{len(entries)} 个接口都没有成功：" + "；".join(hints),
                            )
                        raise
                    break
            fallback_from = name
        raise AssertionError("unreachable")

    async def upscale(self, data: bytes, width: int, height: int):
        """Upscale one picture through the official ``/ai/upscale`` endpoint.

        The upscale call carries the picture as an ``image`` part plus a small
        JSON ``request`` part naming the enhancer model and a declared blur
        sigma, and reads a zip archive back; a bare picture is accepted too
        because some relays skip the archive. ``width``/``height`` describe the
        bytes handed in and only feed the log line and the check that the
        result really grew.
        """
        request = {
            "image": "image",
            "model": UPSCALE_MODEL,
            "declared_blur_sigma": 0,
        }
        started = time.monotonic()

        async def accept(body, provider):
            try:
                result = await asyncio.to_thread(verify_image, body)
                out_width, out_height = await asyncio.to_thread(image_size, result)
            except ValueError as exc:
                self.rejected(provider, started, "超分接口返回的图片无法读取")
                error = RemoteError("超分接口返回的图片无法读取", provider=provider)
                error.recorded = True
                raise error from exc
            if (out_width < width or out_height < height
                    or out_width * out_height <= width * height):
                self.rejected(provider, started, "超分结果没有比原图大")
                reason = f"超分结果是 {out_width}x{out_height}，没有比原图大"
                error = RemoteError(reason, provider=provider, hint=reason)
                error.recorded = True
                raise error
            self.health.record(
                provider, True, elapsed=(time.monotonic() - started) * 1000
            )
            return result, out_width, out_height

        try:
            (result, out_width, out_height), name, _fallback = await self.post(
                UPSCALE_ENDPOINT,
                request,
                files=[("image", "blob", "image/png", data)],
                accept=accept,
            )
        except RemoteError as exc:
            # Relays forward generation but usually not the upscale endpoint,
            # and they answer 403/404 instead of a picture. Say what is missing
            # so the user stops retrying, and keep the upstream identifiers for
            # a support ticket.
            if exc.status in {403, 404, 405, 501}:
                message = "这个接口不支持放大"
                if exc.request_id:
                    message += f"，request_id={exc.request_id}"
                raise RemoteError(
                    message,
                    exc.status,
                    provider=exc.provider,
                    fallback_from=exc.fallback_from,
                    hint="这个接口不支持放大",
                    request_id=exc.request_id,
                    unaccepted=exc.unaccepted,
                ) from exc
            raise
        logger.info(
            "超分：%sx%s -> %sx%s provider=%s",
            width,
            height,
            out_width,
            out_height,
            self.label(name),
        )
        return result

    async def augment(
        self,
        data: bytes,
        width: int,
        height: int,
        action: str,
        *,
        prompt=None,
        defry=0,
    ):
        """Run one picture tool and return its pictures in archive order.

        The endpoint takes the picture itself plus a short request part naming
        the tool; the reply is a zip. Background removal always answers with
        three pictures (cut-out, generated background, blend) and the archive
        order is that order, so callers keep it instead of guessing by size.
        Encodings are returned untouched: a transparent PNG has to stay
        transparent, so nothing here goes through the RGB normalizer.
        """
        if action not in AUGMENT_ACTIONS:
            raise ValueError("图片工具只能选 " + "、".join(AUGMENT_ACTIONS))
        request = {
            "req_type": action,
            "use_new_shared_trial": True,
            "width": width,
            "height": height,
            "image": "image",
        }
        if action in AUGMENT_PROMPT_ACTIONS:
            # 官网只有这两个工具认提示词和 defry；上色的空提示词也照发。
            request["prompt"] = str(prompt or "")
            request["defry"] = augment_defry(defry)
        started = time.monotonic()

        async def accept(body, provider):
            try:
                pictures = await asyncio.to_thread(unwrap_images, body)
                wanted = len(AUGMENT_VARIANTS.get(action, ())) or 1
                if len(pictures) != wanted:
                    logger.warning(
                        "图片工具 %s 返回 %d 张，预期 %d 张", action, len(pictures), wanted
                    )
                pictures = [
                    await asyncio.to_thread(verify_image, item)
                    for item in pictures[:wanted]
                ]
                problem = (
                    await asyncio.to_thread(cutout_problem, pictures, width, height)
                    if action == "bg-removal"
                    else ""
                )
            except ValueError as exc:
                self.rejected(provider, started, "图片工具返回的图片无法读取")
                error = RemoteError("图片工具返回的图片无法读取", provider=provider)
                error.recorded = True
                raise error from exc
            if problem:
                # 200 不等于抠好了：空图、缩略图都换下一家，别把坏图存进图库。
                self.rejected(provider, started, problem)
                error = RemoteError(f"去背景没抠好：{problem}", provider=provider)
                error.recorded = True
                raise error
            self.health.record(
                provider, True, elapsed=(time.monotonic() - started) * 1000
            )
            return pictures

        try:
            pictures, name, _fallback = await self.post(
                AUGMENT_ENDPOINT,
                request,
                files=[("image", "blob", "image/png", data)],
                accept=accept,
            )
        except RemoteError as exc:
            # Relays forward generation but often not the picture tools, and
            # answer 403/404 instead of a picture; say what is missing so the
            # user stops retrying.
            if exc.status in {403, 404, 405, 501}:
                message = "这个接口不支持图片工具"
                if exc.request_id:
                    message += f"，request_id={exc.request_id}"
                raise RemoteError(
                    message,
                    exc.status,
                    provider=exc.provider,
                    fallback_from=exc.fallback_from,
                    hint="这个接口不支持图片工具",
                    request_id=exc.request_id,
                    unaccepted=exc.unaccepted,
                ) from exc
            raise
        logger.info(
            "图片工具 %s：%dx%d 出 %d 张 provider=%s 字节=%d",
            action,
            width,
            height,
            len(pictures),
            self.label(name),
            sum(len(item) for item in pictures),
        )
        return pictures

    @staticmethod
    def _director_inputs(request: ImageRequest, images):
        """先配对，不复制、解码或缩放原图。"""
        if not request.director or not supports(request.model, "director"):
            return ()
        if isinstance(images, (bytes, bytearray, memoryview)):
            images = (images,)
        return tuple((item, data) for item, data in zip(request.director, images) if data)

    def director_refs(self, request: ImageRequest, director_images):
        """供纯预处理调用；出图路径逐张准备并转成可复用的编码。"""
        return prepare_directors(request.model, self._director_inputs(request, director_images), encoded=False)

    @staticmethod
    def _validate_cache_owner(owner):
        if not isinstance(owner, str):
            raise ValueError("编码缓存归属应为内部任务标识")
        if owner:
            valid_owner(owner)

    async def _encode_vibe_at(self, data, request, entry, *, cache_owner="", information_extracted=None):
        """单条连接内换密钥；缓存只属于实际执行编码的连接。

        每张风格图可以有各自的信息量，缓存键也要带上它，否则同一张图配不同
        信息量会互相顶掉。
        """
        info = request.vibe_info if information_extracted is None else information_extracted
        name, protocol, base_url, keys, _proxy = entry
        if not isinstance(data, (bytes, bytearray, memoryview)) or not data or len(data) > MAX_IMAGE:
            raise ValueError("待编码图片应为 1 字节至 24 MB")
        data = bytes(data)
        if protocol == "openai" or (name, base_url) in self._no_vibe:
            error = RemoteError("风格参考没有编码成功：当前连接不支持风格参考编码", provider=name)
            error.recorded = True
            raise error

        async def encode():
            # 存储保留原图，上传时才转换成接口要求的格式。
            wire = data if data.startswith(b"\x89PNG\r\n\x1a\n") else await asyncio.to_thread(image_bytes, data)
            # 依次尝试本连接的密钥；只有确认凭据被拒，才换同连接的下一把。
            ring = self.key_ring(name, keys)
            for position, key in enumerate(ring):
                started = time.monotonic()
                try:
                    body = await self.post_once(
                        name, base_url, key, VIBE_ENDPOINT,
                        {"image": "image", "model": model_id(request.model),
                         "information_extracted": info},
                        files=[("image", "blob", "image/png", wire)],
                        retries=0, timeout=self.vibe_timeout(),
                    )
                    try:
                        result = vibe_encoding(body)
                        if not result.strip():
                            raise RemoteError("图片编码结果为空")
                    except RemoteError as exc:
                        self.rejected(name, started, str(exc))
                        exc.recorded = True
                        raise
                except RemoteError as exc:
                    if not exc.recorded:
                        self.health.record(name, False, elapsed=(time.monotonic() - started) * 1000,
                                           error=exc.hint or str(exc))
                        exc.recorded = True
                    if exc.status in {404, 405, 501}:
                        self._no_vibe.add((name, base_url))
                    elif self.cool_key(name, key, exc) and position + 1 < len(ring):
                        continue
                    raise
                self.health.record(name, True, elapsed=(time.monotonic() - started) * 1000)
                return result
            error = RemoteError("风格参考没有编码成功：当前连接没有可用密钥", provider=name)
            error.recorded = True
            raise error

        if cache_owner and self._vibe_cache is not None:
            key = make_vibe_cache_key(cache_owner, bytes(data), request.model, info,
                                      protocol=protocol, base_url=base_url, provider_id=name)
            try:
                return await self._vibe_cache.get_or_encode(key, encode)
            except RemoteError as exc:
                error = RemoteError(str(exc), exc.status, provider=name,
                                    hint=exc.hint, request_id=exc.request_id)
                error.recorded = exc.recorded
                raise error from exc
        return await encode()

    async def encode_vibe(self, data: bytes, request: ImageRequest, *, cache_owner: str = "",
                          information_extracted=None) -> str:
        """按连接次序尝试编码；缺少任务归属时不读写持久缓存。"""
        self._validate_cache_owner(cache_owner)
        entries = await self.route()
        hints = []
        last = None
        skipped = 0
        for entry in entries:
            name, protocol, base_url, _keys, _proxy = entry
            if protocol == "openai":
                skipped += 1
                continue
            if (name, base_url) in self._no_vibe:
                continue
            try:
                return await self._encode_vibe_at(data, request, entry, cache_owner=cache_owner,
                                                  information_extracted=information_extracted)
            except RemoteError as exc:
                last = exc
                hints.append(f"{self.label(name)} {exc.hint or exc}")
        if not hints:
            if skipped:
                raise RemoteError("风格参考没有编码成功：当前连接不支持风格参考编码")
            raise RemoteError("风格参考没有编码成功：所有接口都不支持风格参考编码")
        raise RemoteError(
            "风格参考没有编码成功：" + "；".join(hints),
            getattr(last, "status", None), hint=getattr(last, "hint", None),
            request_id=getattr(last, "request_id", None),
        )

    async def vibe_refs(self, request: ImageRequest, reference, vibe_image, *, cache_owner="", connection=None):
        """按输入次序展开图片；每张按自己的信息量编码，同连接重试复用结果。"""
        wanted = request.effective_vibes()
        if not wanted or not supports(request.model, "vibe"):
            return []
        sources = vibe_sources(vibe_image)
        if not sources and reference:
            sources = [reference]
        if not sources or not supports(request.model, "vibe_encoding"):
            return []
        # 条目数和图片数对不上时按单张默认值兜底，不让请求半路丢字段。
        infos = ([item.info for item in wanted] if len(wanted) == len(sources)
                 else [request.vibe_info] * len(sources))
        if connection is not None:
            return [await self._encode_vibe_at(data, request, connection, cache_owner=cache_owner,
                                               information_extracted=info)
                    for data, info in zip(sources, infos)]
        if cache_owner:
            return [await self.encode_vibe(data, request, cache_owner=cache_owner,
                                           information_extracted=info)
                    for data, info in zip(sources, infos)]
        return [await self.encode_vibe(data, request, information_extracted=info)
                for data, info in zip(sources, infos)]

    async def generate(
        self,
        request: ImageRequest,
        reference=None,
        notes=None,
        vibe_image=None,
        director_images=(),
        mask=None,
        *,
        cache_owner: str = "",
    ):
        self._validate_cache_owner(cache_owner)
        entries = await self.route()
        # The switch is per connection, but a fallback can land on any of
        # them. Clamp once up front when at least one connection asks for it,
        # so a later attempt cannot slip a larger request through; the
        # per-connection clamp in generate_once stays as the final guard.
        # 扩图的画布和蒙版必须同尺寸，按次计费也不能在这里缩。
        if (
            any(self.cost_limit(name) for name, *_rest in entries)
            and not request.enhanced
            and not request.outpaint
        ):
            width, height = fit_cost(request.width, request.height)
            request = replace(request, width=width, height=height)
        # Resolve the seed once: a fallback attempt must replay the same
        # request, and the recorded number has to match what was sent.
        request = replace(request, seed=request.seed or secrets.randbits(32))
        # Precise references and Vibe Transfer share one slot, and the precise
        # ones win; encoding vibes for a body that will not carry them would
        # cost an extra call and still change nothing.
        pairs = self._director_inputs(request, director_images)
        directors = ()
        if pairs and mask and not precise_capabilities(request.model).infill:
            # 不支持的组合先跳过；不打开或加工这些图片，提醒保持不变。
            logger.info("重绘不支持精确参考，已略过 model=%s count=%d", request.model, len(pairs))
            if notes is not None:
                notes.append("当前型号重绘不带精确参考，这次只按原图和蒙版重画")
        elif pairs:
            directors = await self._image_work(prepare_directors, request.model, pairs, encoded=True)
        if directors and request.effective_vibes():
            logger.info("精确参考和风格参考不能同时用，这次只发精确参考")
        scoped_vibes = bool(cache_owner and request.effective_vibes() and not (directors or mask))
        sources = ()
        if scoped_vibes:
            if not (supports(request.model, "vibe") and supports(request.model, "vibe_encoding")):
                raise RemoteError("当前型号不支持风格参考编码")
            sources = tuple(vibe_sources(vibe_image)) or ((reference,) if reference else ())
            if not sources:
                raise RemoteError("风格参考图片不可用，不会改为无参考生成")
        # 有明确归属的编码跟随连接切换；同一连接的重试不再次编码。
        vibes = [] if (directors or mask or scoped_vibes) else await self.vibe_refs(request, reference, vibe_image)
        if vibes:
            # A provider that could not encode the reference cannot honor the
            # transfer either; keep the configured order but demote the ones
            # that already answered "no encoder" during this process.
            usable = [
                entry for entry in entries if (entry[0], entry[2]) not in self._no_vibe
            ]
            entries = usable or entries
        fallback_from = None
        hints = []
        all_unaccepted = True
        all_retry_safe = True
        longest_retry_after = 0.0
        started = time.monotonic()
        for index, (name, _protocol, base_url, keys, _proxy) in enumerate(entries):
            ring = self.key_ring(name, keys)
            last = index == len(entries) - 1
            encoded_here = False
            for position in range(len(ring)):
                key = ring[position]
                attempt = time.monotonic()
                logger.info(
                    "出图请求：provider=%s model=%s 尺寸=%sx%s 第 %d 家",
                    self.label(name),
                    request.model,
                    request.width,
                    request.height,
                    index + 1,
                )
                encoding_attempt = scoped_vibes and not encoded_here
                try:
                    if encoding_attempt:
                        vibes = await self.vibe_refs(request, None, sources, cache_owner=cache_owner,
                                                     connection=(name, _protocol, base_url, keys, _proxy))
                        encoded_here = True
                        # 等待编码时凭据可能刚被拒；重新排序但保留冷却者兜底。
                        ring = self._attempt_keys(name, ring, include_cooling=True)
                        key = ring[position]
                    encoding_attempt = False
                    result = await self.generate_on(
                        request,
                        reference,
                        name,
                        base_url,
                        key,
                        fallback_from,
                        _protocol,
                        vibes=vibes,
                        directors=directors,
                        mask=mask,
                        notes=notes,
                    )
                except RemoteError as exc:
                    # 后一家明确拒绝，也不能抹掉前一家可能已经出图的事实。
                    all_unaccepted = all_unaccepted and (encoding_attempt or exc.unaccepted)
                    if isinstance(exc.retry_after, (int, float)) and math.isfinite(exc.retry_after):
                        longest_retry_after = max(longest_retry_after, exc.retry_after)
                    all_retry_safe = all_retry_safe and not encoding_attempt and exc.retry_safe
                    # 这里都是没出图：编码步骤在生成之前，失败直接按顺序换下一家。
                    # An HTTP failure already reached the ledger in post_once;
                    # only a body rejected after a 2xx is counted here.
                    if not exc.recorded:
                        self.health.record(
                            name,
                            False,
                            elapsed=(time.monotonic() - attempt) * 1000,
                            error=exc.hint or str(exc),
                        )
                    exc.provider, exc.fallback_from = name, fallback_from
                    # 没出图就换下一家，一路试到出图为止；熔断只决定先试谁。
                    # 超时、断连这类结果不明的情况，上一家可能已经在生成，这一单
                    # 有被重复计费的风险，所以照实写进任务备注而不是悄悄重来。
                    if notes is not None:
                        reason = exc.hint or exc
                        if last:
                            notes.append(
                                f"{self.label(name)} 没出图（{reason}），没有别的接口了"
                            )
                        else:
                            notes.append(
                                f"{self.label(name)} 没出图（{reason}），换下一家重画"
                            )
                    # 只有明确被拒（401/403）才换同连接的密钥；结果不明的失败
                    # 直接换下一家，免得把可能已经出图的一单在同一个上游再发一次。
                    cooled = (
                        not encoding_attempt
                        and exc.unaccepted
                        and self.cool_key(name, key, exc)
                    )
                    if cooled and position + 1 < len(ring):
                        continue
                    hints.append(f"{self.label(name)} {exc.hint or exc}")
                    if exc.request_id:
                        logger.warning(
                            "出图失败：provider=%s 原因=%s request_id=%s",
                            self.label(name),
                            exc.hint or exc,
                            exc.request_id,
                        )
                    else:
                        logger.warning(
                            "出图失败：provider=%s 原因=%s",
                            self.label(name),
                            exc.hint or exc,
                        )
                    if last:
                        exc.unaccepted = all_unaccepted
                        exc.retry_safe = all_retry_safe
                        if longest_retry_after > 0:
                            exc.retry_after = longest_retry_after
                        if len(entries) > 1:
                            exc.args = (
                                f"{len(entries)} 个接口都没有成功：" + "；".join(hints),
                            )
                        raise
                    break
                self.health.record(name, True, elapsed=(time.monotonic() - attempt) * 1000)
                logger.info(
                    "出图完成：provider=%s model=%s 尺寸=%sx%s 用时=%.1fs",
                    self.label(name),
                    request.model,
                    request.width,
                    request.height,
                    time.monotonic() - started,
                )
                return self.check_echo(request, result, name, _protocol, notes)
            fallback_from = name
        raise AssertionError("unreachable")

    async def generate_on(
        self,
        request,
        reference,
        name,
        base_url,
        key,
        fallback_from,
        protocol,
        *,
        vibes,
        directors,
        mask,
        notes,
    ):
        """单条连接上的参数重试复用已经确定的种子和编码。

        只在接口明确未受理（4xx）时调整：先看它是否列出了自己认的尺寸档位，
        换一档再发；没有尺寸可换、或换了还不行，再退到图生图降强度。两次都
        只做一次，且 4xx 表示这次没扣费。
        """
        attempt = request
        snapped = False
        calmed = False
        while True:
            try:
                return await self.generate_once(
                    attempt,
                    reference,
                    name,
                    base_url,
                    key,
                    fallback_from,
                    protocol,
                    vibes=vibes,
                    directors=directors,
                    mask=mask,
                )
            except RemoteError as exc:
                if not snapped and not mask and exc.unaccepted and exc.status in {400, 422}:
                    # 关掉省钱限制时也不许为了通过校验而悄悄放大尺寸、抬高费用。
                    limit = (
                        COST_PIXELS
                        if self.cost_limit(name)
                        else attempt.width * attempt.height
                    )
                    picked = size_snap(
                        attempt.width, attempt.height, exc.sizes, limit=limit
                    )
                    if picked:
                        snapped = True
                        logger.info(
                            "按接口尺寸重试：%sx%s → %sx%s provider=%s",
                            attempt.width,
                            attempt.height,
                            picked[0],
                            picked[1],
                            self.label(name),
                        )
                        if notes is not None:
                            notes.append(
                                f"接口只认固定尺寸，改成 {picked[0]}×{picked[1]} 重试过"
                            )
                        attempt = replace(attempt, width=picked[0], height=picked[1])
                        continue
                # 只有明确参数拒绝才调整强度；未知结果与鉴权拒绝不走此重试。
                if (
                    not calmed
                    and reference
                    and not mask
                    and exc.unaccepted
                    and exc.status in {400, 422}
                    and attempt.strength != IMG2IMG_RETRY_STRENGTH
                ):
                    calmed = True
                    logger.info("图生图重试：强度降到 0.6，provider=%s", self.label(name))
                    if notes is not None:
                        notes.append("图生图强度降到 0.6 重试过")
                    attempt = replace(attempt, strength=IMG2IMG_RETRY_STRENGTH)
                    continue
                raise

    def check_echo(self, request, result, name, protocol, notes):
        """Relays that speak the OpenAI protocol often redraw with their own
        defaults. Rather than record a seed that never made the file, keep the
        seed the picture actually carries and say what happened."""
        if protocol != "openai":
            return result
        try:
            data, provider, fallback_from, seed = result
        except (TypeError, ValueError):
            return result
        try:
            info = metadata.read(data) or {}
        except Exception:  # noqa: BLE001 - a broken comment must not lose the image
            return result
        actual = info.get("seed")
        # A zero is what relays stamp when they ignore the seed, so it says
        # nothing about the picture; keep the number the caller asked for.
        if (
            not isinstance(actual, int)
            or isinstance(actual, bool)
            or actual <= 0
            or actual == seed
        ):
            return result
        logger.warning(
            "接口自己改了参数：provider=%s 请求 seed=%d 实际 seed=%d 实际步数=%s",
            self.label(name),
            seed,
            actual,
            info.get("steps"),
        )
        if notes is not None:
            notes.append("这条接口按自己的参数出图，种子和步数不是我们给的那份")
        return data, provider, fallback_from, actual
        raise AssertionError("unreachable")

    async def generate_once(
        self,
        request,
        reference,
        name,
        base_url,
        key,
        fallback_from=None,
        protocol="openai",
        *,
        vibes=(),
        directors=(),
        mask=None,
    ):
        # Only the native protocol carries image+mask; an OpenAI relay would
        # quietly ignore the second picture, so fail over to another entry.
        if mask and protocol == "openai":
            raise RemoteError("这条连接不支持局部重画", unaccepted=True)
        # End-to-end enhance is a native-only field; an OpenAI relay would drop
        # it and silently return a plain upscale-sized picture.
        if request.upscaled_enhance and protocol == "openai":
            raise RemoteError("这条连接不支持增强放大", unaccepted=True)
        # Infill runs on the matching -inpainting checkpoint. A relay that only
        # carries the other generation must fail clearly: NAI 4.5 and NAI 5 are
        # billed differently, so switching families silently is never allowed.
        wire_model = model_id(request.model)
        compact = is_medium(request.model)
        if mask and name not in self._infill_base:
            wire_model = inpaint_model(wire_model)
        if (
            self.cost_limit(name)
            and not request.enhanced
            and not request.outpaint
        ):
            width, height = fit_cost(request.width, request.height)
            if (width, height) != (request.width, request.height):
                request = replace(request, width=width, height=height)
        # A zero seed means "pick one", and every provider gets the same number
        # so the caller can record what was actually requested.
        seed = request.seed or secrets.randbits(32)
        if protocol != "openai":
            structure = character_prompt(request.model, request.prompt, request.negative_prompt)
            count = len(structure["char_captions"])
            centers = request.character_centers
            if centers:
                # Explicit placement wins over the automatic table; the
                # caption lists and the prompt list are parallel, so they all
                # move together and centers past the last caption are dropped.
                for index, (x, y) in enumerate(centers):
                    if index >= count:
                        break
                    for captions in ("char_captions", "char_negative_captions"):
                        structure[captions][index]["centers"] = [{"x": x, "y": y}]
                    if index < len(structure["characterPrompts"]):
                        structure["characterPrompts"][index]["center"] = {"x": x, "y": y}
            negative = strip_multi_character_uc(
                request.negative_prompt, count, from_preset=request.negative_from_preset
            )
            parameters = {
                "params_version": 4,
                "width": request.width,
                "height": request.height,
                "steps": request.steps,
                "scale": request.scale,
                "sampler": request.sampler,
                "noise_schedule": request.noise_schedule,
                "cfg_rescale": request.cfg_rescale,
                "negative_prompt": negative,
                "n_samples": 1,
                "seed": seed,
                "qualityPresetId": quality_preset(request.model, request.quality),
                "image_format": "png",
                "controlnet_strength": 1,
                "legacy": False,
                "v4_prompt": {
                    "caption": {
                        "base_caption": structure["base_caption"],
                        "char_captions": structure["char_captions"],
                    },
                    # Coordinates only place characters relative to each other;
                    # with a single caption they add nothing and the official
                    # client keeps them off, so only 2+ characters switch them
                    # on. Explicit centers for one caption are still written
                    # into the caption (they are inert without the flag), which
                    # keeps the request shape stable across character counts.
                    "use_coords": count >= 2,
                    "use_order": True,
                },
                "v4_negative_prompt": {
                    "caption": {
                        "base_caption": negative,
                        "char_captions": structure["char_negative_captions"],
                    },
                    "legacy_uc": False,
                },
                "characterPrompts": structure["characterPrompts"],
            }
            # Medium 档由服务端固定 14 步与采样方式，不收细节生成方式和 CFG
            # 修正；照发会被忽略或直接报参数错误，所以干脆不发这两个字段。
            if compact:
                parameters.pop("noise_schedule", None)
                parameters.pop("cfg_rescale", None)
            # Every family takes the string id on the official API; "none"
            # omits the field so only the free-text from the settings is sent.
            if request.uc_preset != "none":
                parameters["ucPresetId"] = request.uc_preset
            # The endpoint keys off the prompt structure, not the model
            # name: V4, V4.5 and V5 all use the v4 structure and therefore all
            # send autoSmea=false, while sm/sm_dyn only exist for the pre-v4
            # samplers and are never sent for these families. The request keeps
            # its SMEA switches because the Anlas estimate still uses them.
            parameters["autoSmea"] = False
            # V5 的 Max 档由服务端端到端放大，宽高保持源图，不再本地缩。
            if request.upscaled_enhance:
                parameters["upscaled_enhance"] = True
            # Variety+ delays CFG to a higher sigma; only emit the field when
            # the user opts in and the family implements it. An absent key is
            # the official default, and a bare null is not accepted by every
            # relay, so stay silent; V5 dropped the parameter entirely.
            if request.variety_plus and supports(request.model, "variety_plus"):
                latents = (request.width // 8) * (request.height // 8)
                # 基准与当前潜空间都有四个通道，抵消后按面积的平方根缩放。
                parameters["skip_cfg_above_sigma"] = 58 * (
                    (latents / (104 * 152)) ** 0.5
                )
            elif request.variety_plus:
                note_variety_skip(request.model)
            if directors:
                # Precise references: five parallel lists, one entry per image.
                # The caption, the second strength and the pixel preparation
                # differ per family, so ask the capability table once and use
                # it for all three; the normalization flag has to be on for the
                # server to read the pair of strengths as written.
                capabilities = precise_capabilities(request.model)
                parameters.update(
                    director_reference_images=[
                        data if isinstance(data, str) else encode_image(data) for _, data in directors
                    ],
                    director_reference_descriptions=[
                        {
                            "caption": {
                                "base_caption": item.caption(outfit=capabilities.outfit),
                                "char_captions": [],
                            },
                            "legacy_uc": False,
                        }
                        for item, _data in directors
                    ],
                    director_reference_information_extracted=[
                        item.info for item, _data in directors
                    ],
                    director_reference_strength_values=[
                        item.strength for item, _data in directors
                    ],
                    director_reference_secondary_strength_values=[
                        item.secondary_strength(capabilities) for item, _data in directors
                    ],
                    normalize_reference_strength_multiple=True,
                )
            elif vibes:
                # Vibe Transfer: encoded pictures already carry the amount of
                # information that was extracted, so only the encodings and
                # their strengths travel; raw pictures still need the separate
                # information list because the server has to extract it.
                parameters.update(
                    reference_image_multiple=list(vibes),
                    reference_strength_multiple=scaled_strengths(
                        vibe_strengths(request, len(vibes))
                    ),
                    normalize_reference_strength_multiple=len(vibes) > 1,
                )
            action = "generate"
            if reference:
                action = "img2img"
                parameters.update(
                    strength=request.strength,
                    noise=request.noise,
                    # Without this the same seed does not rebuild the same
                    # img2img result, because the noise pass starts one step
                    # earlier than the sampler seed.
                    extra_noise_seed=(seed - 1) % 4294967296,
                )
                if protocol == "native" and not mask:
                    # 第三方原生接口使用 JSON 内的底图；官方连接仍沿用 multipart。
                    parameters.update(
                        image=await self._image_work(encode_image, reference),
                        img2img={"strength": request.strength, "color_correct": True},
                    )
            if mask:
                # NovelAI infill takes the picture and the white-on-black mask
                # as base64 inside parameters; no multipart part is involved.
                action = "infill"
                parameters.update(
                    image=await self._image_work(encode_image, reference),
                    mask=await self._image_work(encode_image, mask),
                    strength=request.strength,
                    noise=request.noise,
                    extra_noise_seed=(seed - 1) % 4294967296,
                    img2img={"strength": request.strength, "color_correct": True},
                )
            payload = {
                "input": request.prompt,
                # A request may carry a short key; the wire always takes the id.
                "model": wire_model,
                "action": action,
                "parameters": parameters,
            }
            try:
                body = await self.post_once(
                    name,
                    base_url,
                    key,
                    "/ai/generate-image",
                    payload,
                    files=(
                        [("image", "image.png", "image/png", reference)]
                        if reference and not mask and protocol != "native"
                        else None
                    ),
                )
            except RemoteError as exc:
                if (
                    mask
                    and exc.unaccepted
                    and exc.status == 404
                    and (exc.hint or "").startswith("模型名不被这个接口支持")
                ):
                    base = wire_model.removesuffix("-inpainting")
                    if base and base != wire_model:
                        # Some relays expose the base checkpoint and accept
                        # action="infill" without a separate -inpainting
                        # checkpoint. This stays inside the same generation,
                        # so the price tier cannot change.
                        logger.info(
                            "infill 模型缺失，改用同代底模：provider=%s model=%s retry=%s",
                            self.label(name),
                            wire_model,
                            base,
                        )
                        payload["model"] = base
                        try:
                            body = await self.post_once(
                                name,
                                base_url,
                                key,
                                "/ai/generate-image",
                                payload,
                                files=None,
                            )
                        except RemoteError as retry_exc:
                            if retry_exc.unaccepted and retry_exc.status in (400, 404):
                                generation = (
                                    "NAI 4.5"
                                    if family(request.model) == "nai4"
                                    else "NAI 5"
                                )
                                raise RemoteError(
                                    f"这家没有 {generation} 的 inpainting 模型",
                                    retry_exc.status, provider=name, hint=retry_exc.hint,
                                    request_id=retry_exc.request_id, unaccepted=retry_exc.unaccepted,
                                ) from retry_exc
                            raise
                        self._infill_base.add(name)
                    else:
                        generation = (
                            "NAI 4.5" if family(request.model) == "nai4" else "NAI 5"
                        )
                        raise RemoteError(
                            f"这家没有 {generation} 的 inpainting 模型",
                            exc.status, provider=name, hint=exc.hint,
                            request_id=exc.request_id, unaccepted=exc.unaccepted,
                        ) from exc
                else:
                    raise
            # Whatever a 200 carries has to be a picture: an archive with one or
            # more samples, or a bare image. Returning the bytes unread let a
            # relay answer with its own JSON error page and the failure only
            # surfaced later, far from the connection that caused it.
            try:
                result = await asyncio.to_thread(verify_image, body)
            except ValueError as exc:
                if body.startswith(b"PK"):
                    raise RemoteError("官方接口图片包无效，没有重新生成") from exc
                logger.warning(
                    "接口返回的不是图片：provider=%s 长度=%d 开头=%r",
                    self.label(name),
                    len(body),
                    # 200 却不是图，多半是网关自己的错误页；正文里可能带着回显的密钥。
                    redact(body[:60], (key,) if key else ()),
                )
                raise RemoteError("官方接口返回的不是图片，没有重新生成") from exc
            return result, name, fallback_from, seed
        else:
            payload = {
                "model": model_id(request.model),
                "prompt": request.prompt,
                "negative_prompt": request.negative_prompt,
                "size": f"{request.width}x{request.height}",
                "n": 1,
                "response_format": "b64_json",
                "steps": request.steps,
                "scale": request.scale,
                "sampler": request.sampler,
                "noise_schedule": request.noise_schedule,
                "cfg_rescale": request.cfg_rescale,
                "seed": seed,
                "stream": self.stream_for(name),
            }
            if compact:
                # 同上：Medium 档不发细节生成方式与 CFG 修正。
                payload.pop("noise_schedule", None)
                payload.pop("cfg_rescale", None)
            if reference:
                payload.update(
                    action="img2img",
                    image=await self._image_work(encode_image, reference),
                    strength=request.strength,
                    noise=request.noise,
                )
            body = await self.post_once(name, base_url, key, "/v1/images/generations", payload)
        candidates, texts = [], []
        # Every field here comes from a relay that is free to send any JSON
        # shape it likes; a string where a list belongs must read as "no
        # picture", never as an AttributeError outside the retry layer.
        for obj in decode_objects(body):
            if not isinstance(obj, dict):
                continue
            if obj.get("error"):
                raise RemoteError("图片接口返回错误，没有重新生成")
            if "final" in obj and not obj["final"]:
                continue
            data = obj.get("data")
            for item in data if isinstance(data, list) else ():
                if isinstance(item, dict):
                    candidates.append(item.get("b64_json") or item.get("url"))
            images = obj.get("images")
            for item in images if isinstance(images, list) else ():
                candidates.append(item.get("image") if isinstance(item, dict) else item)
            candidates.append(obj.get("b64_json") or obj.get("image"))
            choices = obj.get("choices")
            for choice in choices if isinstance(choices, list) else ():
                if not isinstance(choice, dict):
                    continue
                message = choice.get("message", choice.get("delta", {}))
                if isinstance(message, dict):
                    texts.append(text_content(message.get("content")))
        joined = "".join(texts).strip()
        candidates.extend(re.findall(r"!\[[^\]]*\]\((https?://[^\s]+|data:image/[^ ]+)\)", joined))
        if joined.startswith("data:image/"):
            candidates.append(joined)
        candidates = list(
            dict.fromkeys(value for value in candidates if isinstance(value, str) and value)
        )
        if len(candidates) != 1:
            raise RemoteError("接口未返回唯一图片，没有重新生成")
        value = candidates[0]
        try:
            if value.startswith(("http://", "https://")):
                data = await download(value)
            else:
                encoded = value.split(";base64,", 1)[-1]
                if len(encoded) > MAX_IMAGE * 4 / 3 + 8:
                    raise ValueError("图片超过大小限制")
                data = base64.b64decode(encoded, validate=True)
            return (
                await asyncio.to_thread(verify_image, data),
                name,
                fallback_from,
                seed,
            )
        except ValueError as exc:
            raise RemoteError("接口图片读取失败，没有重新生成") from exc
