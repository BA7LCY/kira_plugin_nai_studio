"""AI 超分设置、统一图片边界与可取消的一次接入。"""

import asyncio
import io
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar
from PIL import Image, ImageOps

from . import upscale_comfy, upscale_http, upscale_script

BACKENDS = ("comfyui", "http", "script")
MAX_SIDE = 4096
FORMATS = ("PNG", "JPEG", "WEBP")


@dataclass(frozen=True)
class Options:
    enabled: bool
    backend: str
    address: str = ""
    workflow: str = ""
    timeout: int = 120


def _address(value, label):
    try:
        value = value.strip()
        url = urlsplit(value)
        port = url.port
        if (
            len(value) <= 2048
            and not re.search(r"[\s\\\x00-\x1f\x7f?#]", value)
            and url.scheme in ("http", "https")
            and url.hostname
            and url.username is None
            and url.password is None
            and (port is None or port > 0)
        ):
            return value
    except (ValueError, AttributeError):
        pass
    raise ValueError(f"{label}须填完整 HTTP 或 HTTPS 地址，不带账号、密码、查询参数或 #")


def options(values):
    if not isinstance(values, dict) or type(values.get("enabled", False)) is not bool:
        raise ValueError("AI 超分设置无效")
    enabled = values.get("enabled", False)
    backend = values.get("backend", "comfyui")
    timeout = values.get("timeout", 120)
    if backend not in BACKENDS or type(timeout) is not int or not 10 <= timeout <= 300:
        raise ValueError("AI 超分接法无效，等待时间须为 10–300 秒")
    if not enabled:
        return Options(False, backend, timeout=timeout)
    if backend == "script":
        path = values.get("script_path", "")
        if not isinstance(path, str):
            raise ValueError("超分脚本路径须为文字")
        path = path.strip()
        upscale_script.resolve_script(path)
        return Options(True, backend, path, timeout=timeout)
    if backend == "http":
        return Options(
            True, backend, _address(values.get("http_url", ""), "超分 HTTP 地址"), timeout=timeout
        )
    workflow = values.get("workflow", "")
    upscale_comfy.validate_workflow(workflow)
    address = _address(values.get("comfy_url", ""), "ComfyUI 地址").rstrip("/")
    return Options(True, backend, address, workflow, timeout)


def _command(text):
    return re.sub(r"`{3}[\s\S]*?`{3}|`[^`\n]*`", "", text)


def requested(text):
    """只接受本条消息里明确的超分叫法，纯提问或否定不算。"""
    text = _command(text)
    action = r"(?:超分(?:辨率)?|ai\s*(?:放大|upscal(?:e|ing)))"
    if not re.search(action, text, re.I):
        return False
    if re.search(
        r"不要|别|不用|不做|无需|不需要|不想|不上传|不发送|禁止|关闭|怎样|怎么|如何|什么|会不会|有没有|原理|介绍|解释|举例|示例|这句话|只回复|翻译|\b(?:don.t|do not|how|what)\b",
        text,
        re.I,
    ):
        return False
    return bool(
        re.search(
            r"请|帮我|给我|这[张幅个]|第[一二三四五六七八九十0-9]+张|nai-|[24]\s*(?:倍|x|×)|\b(?:please|this|image|picture)\b",
            text,
            re.I,
        )
    )


def selection(text):
    """只从可信当前文字取选图和倍数约束，不能由模型补选多张中的一张。"""
    text = _command(text)
    gallery = set(re.findall(r"(?<![a-z0-9-])nai-[a-z0-9-]{1,76}(?![a-z0-9-])", text.lower()))
    names = (
        "一",
        "二",
        "三",
        "四",
        "五",
        "六",
        "七",
        "八",
        "九",
        "十",
        "十一",
        "十二",
        "十三",
        "十四",
        "十五",
        "十六",
    )
    numbers = set()
    for token in re.findall(
        r"第\s*([0-9]{1,2}|十[一二三四五六七八九]?|[一二两三四五六七八九])\s*[张幅]", text
    ):
        numbers.add(
            int(token)
            if token.isascii()
            else names.index(token.replace("两", "二")) + 1
            if token.replace("两", "二") in names
            else 0
        )
    for token in re.findall(r"\b(?:image|picture|photo)\s*#?\s*([0-9]{1,2})\b", text, re.I):
        numbers.add(int(token))
    if len(gallery) > 1 or len(numbers) > 1 or (gallery and numbers):
        raise ValueError("AI 超分一次只处理一张，请指定一个图库编号或附图序号")
    index = next(iter(numbers), None)
    if index is not None and not 1 <= index <= 16:
        raise ValueError("附图序号须为 1 到 16")
    scale = set(
        re.findall(
            r"(?<![\d.])([0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十])\s*(?:倍|[x×](?![a-z0-9]))",
            text,
            re.I,
        )
    )
    values = {"2": 2, "二": 2, "两": 2, "4": 4, "四": 4}
    scales = {values.get(item, 0) for item in scale}
    if len(scales) > 1 or 0 in scales:
        raise ValueError("AI 超分只接受一个倍数：2 倍或 4 倍")
    return next(iter(gallery), ""), index, next(iter(scales), 2)


def png(data, *, factor=1, expected=None):
    what = "超分回图" if expected is not None else "所选图片"
    if not isinstance(data, bytes) or not 0 < len(data) <= upscale_http.MAX_IMAGE:
        raise ValueError(f"{what}为空或超过 24 MB")
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as original:
            if getattr(original, "is_animated", False):
                raise ValueError(f"{what}须为单帧图片")
            if max(original.size) * factor > MAX_SIDE:
                raise ValueError(f"超分结果一边最多 {MAX_SIDE} 像素，请选较小的图或倍数")
            oriented = ImageOps.exif_transpose(original)
            if expected is not None and oriented.size != expected:
                raise ValueError(f"超分服务未返回要求的 {expected[0]}×{expected[1]} 图片，不保存")
            with oriented.convert(
                "RGBA" if "A" in oriented.getbands() or "transparency" in oriented.info else "RGB"
            ) as pixels:
                pixels.info.clear()
                with io.BytesIO() as buffer:
                    pixels.save(buffer, "PNG")
                    encoded = buffer.getvalue()
                    size = pixels.size
    except (Image.DecompressionBombError, OSError, SyntaxError):
        raise ValueError(f"{what}无法完整读成 PNG、JPEG 或 WebP") from None
    if len(encoded) > upscale_http.MAX_IMAGE:
        raise ValueError(f"{what}转成 PNG 后超过 24 MB")
    return encoded, size


@dataclass(frozen=True)
class Result:
    data: bytes
    original: tuple[int, int]
    size: tuple[int, int]


class Upscaler:
    def __init__(self):
        self._task = None
        self._closed = False

    @property
    def busy(self):
        return self._task is not None

    async def run(self, config, data, factor, *, before_transfer):
        if self._closed or not config.enabled:
            raise ValueError("AI 超分尚未开启")
        if self._task is not None:
            raise ValueError("已有一张图在 AI 超分，等它结束再试")
        if type(factor) is not int or factor not in (2, 4):
            raise ValueError("AI 超分只支持 2 倍或 4 倍")
        self._task = asyncio.create_task(self._run(config, data, factor, before_transfer))
        try:
            return await asyncio.wait_for(self._task, config.timeout)
        except asyncio.TimeoutError:
            detail = "脚本已停止等待" if config.backend == "script" else "服务可能还在处理"
            raise ValueError(f"AI 超分等太久，{detail}，没有重新提交") from None
        except ClientError:
            raise ValueError("AI 超分服务连接失败或响应中断，没有重新提交") from None
        finally:
            self._task = None

    async def close(self):
        self._closed = True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _run(self, config, data, factor, before_transfer):
        source, size = await asyncio.to_thread(png, data, factor=factor)
        await before_transfer()
        if config.backend == "script":
            enlarged = await upscale_script.upscale(
                config.address, source, factor, timeout=config.timeout
            )
        else:
            timeout = ClientTimeout(total=config.timeout, connect=min(20, config.timeout))
            async with ClientSession(
                timeout=timeout, trust_env=False, cookie_jar=DummyCookieJar()
            ) as session:
                if config.backend == "comfyui":
                    enlarged = await upscale_comfy.upscale(
                        session,
                        config.address,
                        config.workflow,
                        source,
                        factor,
                        width=size[0],
                        height=size[1],
                    )
                else:
                    enlarged = await upscale_http.upscale(session, config.address, source, factor)
        output, output_size = await asyncio.to_thread(
            png, enlarged, expected=(size[0] * factor, size[1] * factor)
        )
        return Result(output, size, output_size)
