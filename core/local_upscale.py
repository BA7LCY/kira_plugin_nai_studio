"""本机放大：不联网，用 Pillow 的 LANCZOS 把图放大 2 倍或 4 倍。

用途：nai_upscale 没有可用接口、或使用者明确要求本机放大时，直接在这台机器上把图放大。
只做整数倍重采样：宽高严格按 factor 乘开，保留 alpha 通道并输出 PNG；不锐化、不调色，
也不按 EXIF 方向旋转（像素原样放大，结果不带原图的元数据）。

只依赖标准库与 Pillow，纯函数，没有全局状态。
"""

from __future__ import annotations

import io

from PIL import Image

__all__ = ["LocalUpscaleError", "upscale"]

# max_side 的下限：再小就没有放大意义，按「参数填错」处理。
_MIN_MAX_SIDE = 256
# 带 alpha 通道、统一收成 RGBA 的模式。
_ALPHA_MODES = ("RGBA", "LA", "PA", "RGBa", "La")
# 原样保留、直接能存 PNG 的模式。
_PLAIN_MODES = ("RGB", "L")

_MSG_FACTOR = "本机放大只支持 2 倍或 4 倍"
_MSG_UNREADABLE = "这张图打不开，换一张再试"
_MSG_MAX_SIDE_INVALID = "本机放大的尺寸上限无效"


class LocalUpscaleError(ValueError):
    """本机放大过程中可以直接展示给使用者的错误。"""


def upscale(data: bytes, factor: int = 2, *, max_side: int = 4096) -> bytes:
    """按整数倍放大一张图，返回 PNG 字节。

    参数：
        data：原图字节，支持 Pillow 能打开、能存成 PNG 的常见格式；动图只取第一帧。
        factor：放大倍数，只支持 2 或 4。
        max_side：结果任一边的上限，默认 4096，不能小于 256。

    返回：
        放大后的 PNG 字节。RGB/L 保持原模式，带透明度的图（P 模式带透明、LA 等）
        输出 RGBA，其余模式先转 RGB；宽高严格等于原尺寸乘 factor。
    """
    if isinstance(factor, bool) or not isinstance(factor, int) or factor not in (2, 4):
        raise LocalUpscaleError(_MSG_FACTOR)
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < _MIN_MAX_SIDE:
        raise LocalUpscaleError(_MSG_MAX_SIDE_INVALID)

    with _decode(data) as image:
        source = _prepare(image)
        width, height = source.size
        target = (width * factor, height * factor)
        if target[0] > max_side or target[1] > max_side:
            raise LocalUpscaleError(f"本机放大最多到 {max_side} 像素一边，想要更大请用接口放大")
        scaled = source.resize(target, Image.Resampling.LANCZOS)
        # 放大只改像素：不搬原图的 EXIF/ICC/文本块，免得旧尺寸和方向标记误导查看方。
        scaled.info.clear()
        return _encode_png(scaled)


def _decode(data: bytes) -> Image.Image:
    """把字节解码成图片；任何打不开的情况都换成一句使用者能看懂的话。"""

    if not isinstance(data, (bytes, bytearray, memoryview)) or not data:
        raise LocalUpscaleError(_MSG_UNREADABLE)
    image = None
    try:
        image = Image.open(io.BytesIO(bytes(data)))
        image.load()
        return image
    except Exception:  # noqa: BLE001 - 解码异常类型随 Pillow 版本变，统一收口
        if image is not None:
            image.close()
        raise LocalUpscaleError(_MSG_UNREADABLE) from None


def _prepare(image: Image.Image) -> Image.Image:
    """把各种模式收成能直接存 PNG 的模式：有透明度转 RGBA，其余转 RGB。"""

    if image.mode == "P":
        # P 模式的透明度记在 info["transparency"] 里，带透明时转 RGBA，否则转 RGB。
        return image.convert("RGBA" if image.info.get("transparency") is not None else "RGB")
    if image.mode in _ALPHA_MODES:
        return image.convert("RGBA")
    if image.mode in _PLAIN_MODES:
        # RGB/L 的 PNG 也可能用 tRNS 指定透明色，带透明时转 RGBA 才能保住。
        if image.info.get("transparency") is not None:
            return image.convert("RGBA")
        return image
    # CMYK、YCbCr、I、F、1 位图等 PNG 存不下的模式先转 RGB，颜色按 Pillow 的规则换算。
    return image.convert("RGB")


def _encode_png(image: Image.Image) -> bytes:
    """把图像编码成 PNG 字节。"""

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
