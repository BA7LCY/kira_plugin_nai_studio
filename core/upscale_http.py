"""AI 超分的有界 HTTP 读取与通用接口。"""

import json

from aiohttp import FormData

MAX_IMAGE = 24 * 1024 * 1024
MAX_JSON = 256 * 1024
IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})


async def read_body(response, limit, what):
    if not 200 <= response.status < 300:
        raise ValueError(f"{what}失败（HTTP {response.status}），没有重发请求")
    if response.content_length is not None and response.content_length > limit:
        raise ValueError(f"{what}返回太大")
    body = bytearray()
    async for part in response.content.iter_chunked(65536):
        body.extend(part)
        if len(body) > limit:
            raise ValueError(f"{what}返回太大")
    return bytes(body)


async def read_object(response, what):
    body = await read_body(response, MAX_JSON, what)
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        raise ValueError(f"{what}没有返回有效数据") from None
    if not isinstance(value, dict):
        raise ValueError(f"{what}没有返回有效数据")
    return value


async def read_image(response, what):
    body = await read_body(response, MAX_IMAGE, what)
    if not body or response.content_type not in IMAGE_TYPES:
        raise ValueError(f"{what}没有直接返回 PNG、JPEG 或 WebP 图片")
    return body


async def upscale(session, url, data, factor):
    form = FormData()
    form.add_field("image", data, filename="input.png", content_type="image/png")
    form.add_field("scale", str(factor))
    async with session.post(url, data=form, allow_redirects=False) as response:
        return await read_image(response, "超分 HTTP 服务")
