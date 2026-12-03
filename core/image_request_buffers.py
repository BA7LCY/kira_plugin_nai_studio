"""把图像编码和较大的 JSON 请求留在线程中准备。"""

from __future__ import annotations

import asyncio
import base64
import io
import json

from . import precise_buckets
from .domain import precise_capabilities

# 小正文继续使用 aiohttp 的普通 JSON 路径，避免为短提示词增加线程切换。
LARGE_IMAGE_JSON = 1024 * 1024


def encode_image(data):
    return base64.b64encode(data).decode("ascii")


def prepare_directors(model, pairs, *, encoded):
    capabilities = precise_capabilities(model)
    prepare = (
        precise_buckets.prepare
        if capabilities.buckets
        else (precise_buckets.pad if capabilities.fidelity else bytes)
    )
    # 同时只保留当前一张处理后的 PNG；后续连接复用 ASCII，不留整批转换图。
    if encoded:
        return [(item, encode_image(prepare(bytes(data)))) for item, data in pairs]
    return [(item, prepare(bytes(data))) for item, data in pairs]


def large_image_json(payload):
    """检查当前协议里的编码图像字段，总长度达到门槛才换大正文路径。"""
    if not isinstance(payload, dict):
        return False
    parameters = payload.get("parameters")
    total = 0
    for values in (payload, parameters):
        if not isinstance(values, dict):
            continue
        for key in ("image", "mask", "director_reference_images", "reference_image_multiple"):
            value = values.get(key)
            if isinstance(value, str):
                total += len(value)
            elif isinstance(value, (list, tuple)):
                total += sum(len(item) for item in value if isinstance(item, str))
            if total >= LARGE_IMAGE_JSON:
                return True
    return False


def json_body(payload, *, ensure_ascii):
    """分片写入同一字节缓冲，不同时保留整份 JSON 字符串和正文。"""
    with io.BytesIO() as body:
        for part in json.JSONEncoder(ensure_ascii=ensure_ascii).iterencode(payload):
            body.write(part.encode("utf-8"))
        return body.getvalue()


async def image_work(slot, function, *args, **kwargs):
    """限制解码和编码临时量；取消不发送请求，也不让未停的线程抢占下个名额。"""
    async with slot:
        work = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            while not work.done():
                try:
                    await asyncio.shield(work)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not work.cancelled():
                work.exception()
            raise
